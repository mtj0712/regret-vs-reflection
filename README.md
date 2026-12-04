# Regret vs. Reflection: CFR and LLM Self-Play

CSCE 631-D course project. How close does in-context, constitution-guided LLM
self-play (CAI-SP) get to a Nash equilibrium in small two-player zero-sum poker
games, compared with CFR at a matched budget?

## Layout

```
src/games.py          game aliases + the 4-card Kuhn variant (OpenSpiel Python game)
src/policy_tools.py   strategy tables, exact exploitability, feedback, averaging (+ self-test)
src/baselines.py      uniform, CFR, CFR+, simultaneous CFR, MCCFR (outcome/external)
src/selfplay.py       LLM runs: CAI-SP, self-refine, zero-shot; api_call(message, model)
                      is the only code that talks to the AI server (+ free mock model)
src/run_grid.py       runs the full experiment grid in parallel (resumable)
src/check_parallel.py checks that the API function handles parallel calls
src/diagnose_api.py   checks the model IDs and whether each model reasons
src/analyze.py        per-condition figures + data/summary.{md,csv} (no API calls)
src/per_seed.py       per-run numbers behind data/summary.md (no API calls)
src/extra_analysis.py report figures and extra analyses: regret identity, greedy
                      memoryless baseline, cycles, update direction, GPT-5.2 case
                      study, shared replies, permutation tests, cost (no API calls)
constitution.md       the strategic constitution used by CAI-SP
data/baselines/       baseline curves (JSON)
data/runs/            every LLM run: prompts, raw responses, tables, scores (JSON)
data/summary.*        main summary table (analyze.py)
data/extra_summary.*  every extra number quoted in the report (extra_analysis.py)
data/diagnose_api.txt output of diagnose_api.py before the runs
figures/              plots used in the slides and report
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r src/requirements.txt
python src/policy_tools.py                 # self-test (< 1 s)
python src/baselines.py --game kuhn        # ~30 s
python src/baselines.py --game kuhn4       # ~2 min
# LLM runs need a TAMU API key. selfplay.py builds its client at import time,
# so TAMU_API_KEY must be set (to any value) even for --model mock.
export TAMU_API_KEY=<key>
python src/diagnose_api.py                      # model IDs found, reasoning on
python src/check_parallel.py                    # API handles parallel calls
python src/run_grid.py --model protected.gpt-5-mini --seeds 3 --workers 6
python src/run_grid.py --model protected.gpt-5.2 --games kuhn4 --methods zeroshot cai \
    --feedbacks exact --seeds 2 --workers 2
# Analysis (no API calls; reproduces every figure and table from data/)
python src/analyze.py --models protected.gpt-5-mini protected.gpt-5.2  # figures/, data/summary.md
python src/per_seed.py
python src/extra_analysis.py                    # figures/report_*.png, data/extra_summary.md
```

`data/runs/` already holds every LLM response, so `analyze.py`, `per_seed.py`
and `extra_analysis.py` reproduce all figures and tables without any API calls.
Re-running the LLM grid will not give identical numbers: the hosted models are
stochastic and may be updated by the provider (see "Reproducibility limits").

## Setup actually used

| Item | Value |
|---|---|
| Models (TAMU API IDs) | GPT-5 mini: `protected.gpt-5-mini`; GPT-5.2: `protected.gpt-5.2` |
| Endpoint | TAMU AI Chat API, `https://chat-api.tamu.ai/api` (OpenAI-compatible, streaming) |
| Request | one user message per call (no history); `reasoning_effort="medium"` (set in `api_call`); all other sampling parameters at provider defaults; client `max_retries=5` |
| Run dates | LLM runs 2026-12-03, 01:53–10:15 local time (CST); baselines 2026-12-02 |
| Software | Python 3.14.10, OpenSpiel 2.0.2, NumPy 2.5.5, Matplotlib 3.11.2, openai 3.62.2 |
| Seeds | LLM: 3 per condition (GPT-5.2: 2); hand sampling uses `default_rng(1000 + seed)`; MCCFR: seeds 0–9 |
| Budget | 662 model calls (610 GPT-5 mini, 52 GPT-5.2), 9.9 h of summed model latency; 4 retries, 0 unparseable replies, 0 repaired tables |

## Design decisions

- **Games.** `kuhn` = standard Kuhn poker (12 info states). `kuhn4` = an
  unpublished variant: 4 cards (J < Q < K < A), ante 1, bet 2, same action
  structure (16 info states; P1 game value −1/12 vs −1/18 in Kuhn), so the
  equilibrium is not the textbook one and cannot simply be recalled. Leduc was
  a stretch goal and was not run with LLMs.
- **Metric.** OpenSpiel exploitability (NashConv / 2), divided by the
  exploitability of the uniform random policy: 1 = uniform random, 0 = Nash.
- **Matched budgets.** Exact feedback: 25 CAI-SP iterations vs 25 iterations of
  CFR / CFR+ / simultaneous CFR. Sampled feedback: 25 iterations × 20 hands =
  500 hands vs MCCFR at 500 hands (2 hands per MCCFR iteration, one per seat).
- **Same information, different update rule.** In the exact condition the LLM
  gets, for every info state, the counterfactual reach and the expected value of
  each action under the current table: exactly the quantities in CFR's regret
  update (`python src/policy_tools.py` checks that regret matching on them
  reproduces OpenSpiel's simultaneous-update CFR).
- **Averaging.** LLM iterates are averaged the way CFR averages (weighted by
  each player's own reach probability); after t updates the average covers
  iterates 0..t−1, mirroring OpenSpiel's `average_policy()`.
- **Models.** GPT-5 mini runs the full grid (both games; zero-shot, CAI-SP and
  self-refine; exact and sampled feedback; 3 seeds). The proposal planned o3
  for the second model, but o3 was not available on the TAMU API, so GPT-5.2
  replaced it: a check on the variant only (zero-shot and CAI-SP with exact
  feedback; 2 seeds). Within a run, one model plays both seats and writes both
  critique and revision. Two short pilot runs (not included) were not
  analysed.
- **LLM loop.** Starts from the uniform table (like CFR); memoryless (each call
  sees only the current table and its feedback); both seats revised per call;
  invalid tables are repaired (renormalized / uniform) and every repair is
  logged; an unparseable reply is retried once, then the previous table is kept.
- **Secondary metrics.** Dominated-action mass (probability on: folding the top
  card to a bet, calling a bet with the bottom card, P2 checking the top card);
  cycling = mean total-variation change between consecutive iterates; critique
  faithfulness = share of the model's declared changes that its new table
  actually makes; cost = number of calls × seconds per call (token counts are
  not available through the streaming API function).

## Reproducibility limits

- **Shared replies.** In the exact-feedback and zero-shot conditions the prompt
  does not depend on the seed, and the TAMU endpoint returned a stored,
  byte-identical reply (in about 1 s instead of 20–50 s) when an identical
  prompt had already been answered. A later seed therefore replays an earlier
  seed's trajectory until it catches up with that run and diverges. 34 of the
  662 calls were such shared replies (e.g. the three Kuhn self-refine/exact
  seeds agree for iterations 1–8; the two GPT-5.2 zero-shot replies are
  identical). `extra_analysis.py` lists them per run. Sampled-feedback prompts
  differ by seed and are unaffected. A per-run nonce in the prompt would avoid
  this in future runs.
- **Hosted models.** Reasoning tokens are hidden and not logged; the provider
  can update the models behind the IDs, so a re-run can differ. Everything
  computed from `data/` (figures, tables, exploitability) is deterministic.
