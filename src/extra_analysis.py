# Offline analyses for the final report (saved runs only, no API calls).

import glob
import itertools
import json
import os
import time
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from open_spiel.python.algorithms import best_response as br_lib  # noqa: E402
from open_spiel.python.algorithms import cfr  # noqa: E402
from open_spiel.python.algorithms import external_sampling_mccfr as es_mccfr  # noqa: E402

import analyze  # noqa: E402  (shared colours, labels, loaders)
import games  # noqa: E402
import policy_tools as pt  # noqa: E402

ROOT = analyze.ROOT
ITERS = 25
GAMES = ["kuhn", "kuhn4"]
GAME_NAME = {"kuhn": "Kuhn", "kuhn4": "Variant"}
M_MINI, M_52 = "protected.gpt-5-mini", "protected.gpt-5.2"
TOL_REVISIT = 0.02   # mean total variation below this = same table
TOL_INDIFF = 0.01    # |EV(bet) - EV(pass)| at or below this = indifferent
TOL_MOVE = 0.005     # a row "changed" if P(bet) moved by more than this
C = analyze.C
C52, CGREEDY = "#7b5cd6", "#8c564b"
TEXT, TEXT2, REF = analyze.TEXT, analyze.TEXT2, analyze.REF

S = {}   # everything quoted in the report -> data/extra_summary.json
MD = []  # the same as Markdown -> data/extra_summary.md


def md(*lines):
  MD.extend(lines)


def md_table(header, rows):
  md("| " + " | ".join(header) + " |", "|" + "---|" * len(header))
  for r in rows:
    md("| " + " | ".join(str(x) for x in r) + " |")
  md("")


def fmt(v, d=3):
  v = np.asarray(v, dtype=float)
  if v.size == 0:
    return "-"
  return f"{v.mean():.{d}f}" + (f" ± {v.std(ddof=1):.{d}f}" if v.size > 1 else "")


# Loading


def load_all():
  runs = analyze.load_runs(None, ITERS)
  for grp in runs.values():
    grp.sort(key=lambda r: (r["started"], r["seed"]))
  bases = {}
  for g in GAMES:
    with open(os.path.join(ROOT, "data", "baselines", f"{g}.json")) as f:
      bases[g] = json.load(f)
  return runs, bases


def tables_of(run):
  return [it["table"] for it in run["iterations"]]


def llm_conditions(runs):
  return sorted(k for k in runs if k[2] != "zeroshot")


def cond_label(key):
  game, model, method, fb = key
  m = {"cai": "CAI-SP", "refine": "Self-refine", "zeroshot": "Zero-shot"}[method]
  return f"{GAME_NAME[game]}, {analyze.model_name(model)}, {m}" + (f", {fb}" if fb else "")


# Reference dynamics (exact feedback, no LLM)


def greedy_tables(game, eta, iters=ITERS):
  # Memoryless greedy update on the exact feedback (eta = 0.5 is the mock).
  tab = pt.uniform_table(game)
  out = [tab]
  for _ in range(iters):
    fb, _ = pt.exact_feedback(game, tab)
    new = {}
    for k, row in tab.items():
      names = list(row)
      p = np.array([row[n] for n in names])
      if fb[k]["q"] is not None:
        target = np.zeros(len(names))
        target[int(np.argmax([fb[k]["q"][n] for n in names]))] = 1.0
        p = (1 - eta) * p + eta * target
      new[k] = {n: float(x) for n, x in zip(names, p)}
    tab = new
    out.append(tab)
  return out


def cfr_tables(game, kind, iters=ITERS):
  # Current iterates of CFR; element t = the table after t updates.
  if kind == "cfr_sim":
    solver = cfr._CFRSolver(  # pylint: disable=protected-access
        game, regret_matching_plus=False, alternating_updates=False,
        linear_averaging=False)
  else:
    solver = cfr.CFRSolver(game)
  out = [pt.uniform_table(game)]
  for _ in range(iters):
    solver.evaluate_and_update_policy()
    out.append(pt.policy_to_table(game, solver.current_policy(), digits=12))
  return out


def dynamics_stats(game, tables):
  # Iterate/average exploitability and cumulative regret of a table sequence.
  avgs = pt.running_averages(game, tables[:-1])  # avgs[t-1] covers t iterates
  u = pt.uniform_exploitability(game)
  it_norm = [pt.exploitability(game, t) / u for t in tables]
  avg_expl = [pt.exploitability(game, a) for a in avgs]
  return {"iterate_norm": it_norm,
          "avg_norm": [e / u for e in avg_expl],
          "cum_regret": [(t + 1) * 2 * e for t, e in enumerate(avg_expl)]}


# 1. Regret identity


def regret_direct(game, tables, T):
  # R_1^T + R_2^T from the definition (best response minus payoffs earned).
  avg = pt.running_averages(game, tables[:T])[-1]
  pol = pt.as_policy(game, avg)
  best = [br_lib.BestResponsePolicy(game, i, pol).value(game.new_initial_state())
          for i in range(2)]
  earned = np.zeros(2)
  for tab in tables[:T]:
    earned += np.array(pt.exact_feedback(game, tab)[1])
  return float(sum(T * best[i] - earned[i] for i in range(2)))


def cum_regret_from_run(run):
  # Prop. 1 applied to the saved curve: R^T = T * NashConv(average of T).
  return np.array([a["t"] * 2.0 * a["exploitability"]
                   for a in run["running_average"][1:]])


def regret_slope(R, lo=5):
  T = np.arange(1, len(R) + 1)
  m = T >= lo
  return float(np.polyfit(np.log(T[m]), np.log(R[m]), 1)[0])


# 3. Cycles, 4. update direction


def revisits(tables):
  # For t = 3..T: smallest lag k >= 2 (to an iterate t-k >= 1) within TOL.
  lags = []
  for t in range(3, len(tables)):
    for k in range(2, t):
      if pt.table_distance(tables[t], tables[t - k]) < TOL_REVISIT:
        lags.append(k)
        break
  return lags


def recurrence_matrix(tables):
  ts = tables[1:]
  return np.array([[pt.table_distance(a, b) for b in ts] for a in ts])


def update_direction(game, tables):
  # Counts over (iteration, row) pairs with reach > 0 in the previous table.
  c = Counter()
  for t in range(1, len(tables)):
    fb, _ = pt.exact_feedback(game, tables[t - 1])
    for k, f in fb.items():
      if f["q"] is None:
        continue
      gap = f["q"]["bet"] - f["q"]["pass"]
      d = tables[t][k]["bet"] - tables[t - 1][k]["bet"]
      moved = abs(d) > TOL_MOVE
      if abs(gap) <= TOL_INDIFF:
        c["indiff"] += 1
        c["indiff_moved"] += moved
      else:
        c["gap"] += 1
        if moved:
          c["gap_moved"] += 1
          c["toward" if np.sign(d) == np.sign(gap) else "away"] += 1
      c["abs_step"] += abs(d)
      c["rows"] += 1
  return c


def direction_summary(c):
  return {"rows": c["rows"],
          "moved_share_when_gap": c["gap_moved"] / c["gap"] if c["gap"] else None,
          "toward_share_of_moves": c["toward"] / c["gap_moved"] if c["gap_moved"] else None,
          "indifferent_rows": c["indiff"],
          "moved_share_when_indifferent": (c["indiff_moved"] / c["indiff"]
                                           if c["indiff"] else None),
          "mean_abs_step": c["abs_step"] / c["rows"] if c["rows"] else None}


# 6. Shared replies


def first_reply(it):
  a = it.get("attempts") or []
  return a[0]["response"] if a else None


def shared_replies(grp):
  # Per run: iterations with a first reply byte-identical to an earlier run's.
  out = []
  for j, r in enumerate(grp):
    shared, prefix, fast = [], 0, 0
    still_prefix = True
    for it in r["iterations"]:
      rep = first_reply(it)
      if rep is None:
        continue
      same = any(first_reply(q["iterations"][it["t"]]) == rep for q in grp[:j]
                 if len(q["iterations"]) > it["t"])
      if same:
        shared.append(it["t"])
        fast += it["attempts"][0]["latency_s"] < 5.0
      if still_prefix and same:
        prefix += 1
      elif not same:
        still_prefix = False
    out.append({"run_id": r["run_id"], "seed": r["seed"], "started": r["started"],
                "shared_iterations": len(shared), "shared_prefix": prefix,
                "shared_fast_replies": fast,
                "calls": sum(1 for it in r["iterations"] if first_reply(it))})
  return out


# 7. Permutation test


def perm_test(a, b):
  # Exact two-sided permutation test on the difference of means.
  a, b = np.asarray(a, float), np.asarray(b, float)
  pooled, n = np.concatenate([a, b]), len(a)
  obs = abs(a.mean() - b.mean())
  hits = total = 0
  for idx in itertools.combinations(range(len(pooled)), n):
    m = np.zeros(len(pooled), bool)
    m[list(idx)] = True
    hits += abs(pooled[m].mean() - pooled[~m].mean()) >= obs - 1e-12
    total += 1
  return hits / total, total


# Figures

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5,
                     "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.labelsize": 8})


def log_axis(ax, lo=analyze.FLOOR, hi=1.3):
  ax.set_yscale("log")
  ax.set_ylim(lo, hi)
  ticks = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1]
  ax.set_yticks([t for t in ticks if lo <= t <= hi])
  ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
  ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
  ax.axhline(1.0, color=REF, lw=0.9, ls=":")


def fig_main(runs, bases, greedy):
  fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.45), sharey="row",
                           gridspec_kw={"height_ratios": [1.25, 1]})
  H = {}
  for col, g in enumerate(GAMES):
    base = bases[g]
    u = base["uniform_exploitability"]
    # exact feedback, equal iterations
    ax = axes[0, col]
    for color, name in zip(C[2:], ["cfr", "cfr_plus", "cfr_sim"]):
      log = base["exact"][name]
      ts = [0] + [t for t in log["iter"] if t <= ITERS]
      avg = [1.0] + [v / u for v in log["average"][:len(ts) - 1]]
      H[analyze.LABEL[name]], = ax.plot(ts, avg, color=color, lw=1.6)
    gr = greedy[g][0.5]["avg_norm"]
    H["Greedy memoryless update (offline)"], = ax.plot(
        np.arange(0, ITERS + 1), [1.0] + gr, color=CGREEDY, lw=1.3, ls=(0, (4, 2)))
    for color, model, method, lab in [
        (C[0], M_MINI, "cai", "CAI-SP, GPT-5 mini"),
        (C[1], M_MINI, "refine", "Self-refine, GPT-5 mini"),
        (C52, M_52, "cai", "CAI-SP, GPT-5.2")]:
      grp = runs.get((g, model, method, "exact"))
      if not grp:
        continue
      _, avg = analyze.curves(grp)
      t = np.arange(avg.shape[1])
      H[lab], = ax.plot(t[1:], avg[:, 1:].mean(0), color=color, lw=1.9)
      ax.fill_between(t[1:], avg[:, 1:].min(0), avg[:, 1:].max(0), color=color,
                      alpha=0.16, lw=0)
    zs = runs.get((g, M_MINI, "zeroshot", None))
    H["Zero-shot, GPT-5 mini"] = ax.axhline(
        np.mean([r["iterations"][0]["normalized"] for r in zs]), color=TEXT2,
        lw=1.0, ls="-.")
    if (g, M_52, "zeroshot", None) in runs:
      ax.annotate("GPT-5.2 zero-shot = 0 (exact equilibrium)", xy=(25, 0.0057),
                  ha="right", va="bottom", fontsize=7, color=C52)
    ax.set_xlim(0, ITERS)
    ax.set_xlabel("Iteration")
    ax.set_title(f"({'ab'[col]}) {GAME_NAME[g]}: exact action values, equal iterations",
                 loc="left")
    log_axis(ax)
    # sampled feedback, equal hands
    ax = axes[1, col]
    budget = base["matched_budget"]["hands"]
    for color, name in zip(C[2:], ["mccfr_outcome", "mccfr_external"]):
      s = base["sampled"][name]
      h = np.array(s["hands"])
      keep = h <= budget
      avg = np.array(s["average"])[:, keep] / u
      H[analyze.LABEL[name] + " (10 seeds)"], = ax.plot(
          np.concatenate([[0], h[keep]]), np.concatenate([[1], avg.mean(0)]),
          color=color, lw=1.6)
      ax.fill_between(h[keep], avg.min(0), avg.max(0), color=color, alpha=0.12, lw=0)
    for color, method, lab in [(C[0], "cai", "CAI-SP, GPT-5 mini"),
                               (C[1], "refine", "Self-refine, GPT-5 mini")]:
      grp = runs.get((g, M_MINI, method, "sampled"))
      _, avg = analyze.curves(grp)
      x = np.arange(avg.shape[1]) * grp[0]["hands_per_iter"]
      ax.plot(x[1:], avg[:, 1:].mean(0), color=color, lw=1.9)
      ax.fill_between(x[1:], avg[:, 1:].min(0), avg[:, 1:].max(0), color=color,
                      alpha=0.16, lw=0)
    ax.axhline(np.mean([r["iterations"][0]["normalized"] for r in zs]), color=TEXT2,
               lw=1.0, ls="-.")
    ax.set_xlim(0, budget)
    ax.set_xlabel("Hands seen")
    ax.set_title(f"({'cd'[col]}) {GAME_NAME[g]}: sampled hands, equal hands", loc="left")
    log_axis(ax, lo=0.08)
  for ax in axes[:, 0]:
    ax.set_ylabel("Normalized exploitability\nof the running average")
  order = ["CAI-SP, GPT-5 mini", "Self-refine, GPT-5 mini", "CAI-SP, GPT-5.2",
           "Zero-shot, GPT-5 mini", "CFR", "CFR+", "CFR, simultaneous",
           "Greedy memoryless update (offline)", "MCCFR, outcome sampling (10 seeds)",
           "MCCFR, external sampling (10 seeds)"]
  short = {"Greedy memoryless update (offline)": "Greedy memoryless (offline)",
           "MCCFR, outcome sampling (10 seeds)": "MCCFR, outcome (10 seeds)",
           "MCCFR, external sampling (10 seeds)": "MCCFR, external (10 seeds)"}
  fig.legend([H[k] for k in order], [short.get(k, k) for k in order],
             loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), frameon=False,
             fontsize=8, handlelength=1.8, columnspacing=1.2)
  fig.tight_layout(rect=(0, 0.095, 1, 1), h_pad=0.8, w_pad=1.0)
  return fig


def fig_dynamics(runs, cfr_cur, greedy, regrets):
  fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9),
                           gridspec_kw={"width_ratios": [1.3, 1, 1]})
  g = "kuhn4"
  ax = axes[0]
  H = {}
  for kind, color, lab in [("cfr", C[2], "CFR"), ("cfr_sim", C[4], "CFR, simultaneous")]:
    H[lab], = ax.plot(range(ITERS + 1), cfr_cur[g][kind]["iterate_norm"],
                      color=color, lw=1.5)
  for color, model, method, lab in [
      (C[0], M_MINI, "cai", "CAI-SP, GPT-5 mini"),
      (C[1], M_MINI, "refine", "Self-refine, GPT-5 mini"),
      (C52, M_52, "cai", "CAI-SP, GPT-5.2")]:
    for r in runs[(g, model, method, "exact")]:
      seq = np.array([it["normalized"] for it in r["iterations"]])
      H[lab], = ax.plot(range(len(seq)), seq, color=color, lw=0.9, alpha=0.85)
      hit = np.where(seq < 1e-9)[0]
      if hit.size:
        H["exact equilibrium reached"], = ax.plot(
            hit, np.zeros_like(hit, float), ls="none", marker="*", ms=8,
            color=C52, mec="white", mew=0.5)
  ax.axhline(1.0, color=REF, lw=0.9, ls=":")
  ax.set_xlim(0, ITERS)
  ax.set_ylim(-0.04, 1.85)
  ax.set_xlabel("Iteration")
  ax.set_ylabel("Normalized exploitability\nof the current iterate")
  ax.set_title("(a) Variant: current iterates", loc="left")
  for j, gg in enumerate(GAMES):
    ax = axes[1 + j]
    T = np.arange(1, ITERS + 1)
    for color, key, lab in [
        (C[0], (gg, M_MINI, "cai", "exact"), "CAI-SP, GPT-5 mini"),
        (C[1], (gg, M_MINI, "refine", "exact"), "Self-refine, GPT-5 mini"),
        (C52, (gg, M_52, "cai", "exact"), "CAI-SP, GPT-5.2")]:
      if key not in regrets:
        continue
      R = np.array(regrets[key])
      ax.plot(T, R.mean(0), color=color, lw=1.8)
      ax.fill_between(T, R.min(0), R.max(0), color=color, alpha=0.16, lw=0)
    ax.plot(T, cfr_cur[gg]["cfr_sim"]["cum_regret"], color=C[4], lw=1.6)
    H["Greedy memoryless update (offline)"], = ax.plot(
        T, greedy[gg][0.5]["cum_regret"], color=CGREEDY, lw=1.3, ls=(0, (4, 2)))
    a = cfr_cur[gg]["cfr_sim"]["cum_regret"][4]
    H["slope 1 (linear regret)"], = ax.plot(T, a * T / 5, color=REF, lw=0.9, ls="--")
    H["slope 1/2"], = ax.plot(T, a * np.sqrt(T / 5), color=REF, lw=0.9, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, ITERS)
    ax.set_xticks([1, 2, 5, 10, 25])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Iterates averaged, T")
    ax.set_title(f"({'bc'[j]}) {GAME_NAME[gg]}: regret", loc="left")
  axes[1].set_ylabel("Cumulative regret $R_1^T + R_2^T$")
  order = ["CAI-SP, GPT-5 mini", "Self-refine, GPT-5 mini", "CAI-SP, GPT-5.2",
           "exact equilibrium reached", "CFR", "CFR, simultaneous",
           "Greedy memoryless update (offline)", "slope 1 (linear regret)", "slope 1/2"]
  fig.legend([H[k] for k in order], order, loc="lower center", ncol=5,
             bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=7)
  fig.tight_layout(rect=(0, 0.15, 1, 1), w_pad=1.6)
  return fig


def fig_recurrence(panels):
  fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.45))
  im = None
  for ax, (title, M) in zip(axes, panels):
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=0.6, origin="upper",
                   extent=(0.5, M.shape[0] + 0.5, M.shape[0] + 0.5, 0.5),
                   interpolation="nearest")
    ax.set_title(title, loc="left", fontsize=7.5)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.set_yticks([1, 5, 10, 15, 20, 25])
    ax.grid(False)
    ax.set_xlabel("Iteration")
  axes[0].set_ylabel("Iteration")
  fig.tight_layout(rect=(0, 0, 0.92, 1), w_pad=0.6)
  cax = fig.add_axes((0.93, 0.2, 0.012, 0.65))
  cb = fig.colorbar(im, cax=cax)
  cb.set_label("Mean TV distance", fontsize=7)
  cb.ax.tick_params(labelsize=7)
  return fig


# Main


def main():
  t0 = time.time()
  runs, bases = load_all()
  G = {g: games.load(g) for g in GAMES}
  md("# Extra analyses for the final report",
     "",
     "Generated by `python src/extra_analysis.py` from data/runs and "
     "data/baselines (no API calls). Normalized exploitability: uniform random "
     "= 1, Nash = 0. n = number of runs (seeds). ± = sample sd.", "")

  # game facts
  facts = {}
  for g in GAMES:
    t = bases[g]["tables"]["cfr_plus_average_T1000"]
    facts[g] = {"info_states": len(pt.infostate_info(G[g])),
                "uniform_exploitability": pt.uniform_exploitability(G[g]),
                "p1_value_cfr_plus_T1000": pt.exact_feedback(G[g], t)[1][0],
                "cfr_plus_T1000_avg_normalized": pt.normalized_exploitability(G[g], t),
                "cfr_plus_T1000_avg_pure_rows": pt.pure_row_share(t)}
  S["games"] = facts
  md("## Games", "")
  md_table(["game", "info states", "uniform exploitability", "P1 value (CFR+ T=1000)",
            "CFR+ T=1000 avg (normalized)"],
           [[g, f["info_states"], f"{f['uniform_exploitability']:.4f}",
             f"{f['p1_value_cfr_plus_T1000']:+.5f}",
             f"{f['cfr_plus_T1000_avg_normalized']:.5f}"] for g, f in facts.items()])

  # 1. regret identity
  max_err, regrets = 0.0, {}
  for key in llm_conditions(runs):
    for r in runs[key]:
      tabs = tables_of(r)
      R = cum_regret_from_run(r)
      for T in (1, 5, 10, ITERS):
        max_err = max(max_err, abs(regret_direct(G[key[0]], tabs, T) - R[T - 1]))
      regrets.setdefault(key, []).append(R.tolist())
  S["regret_identity_max_abs_error"] = max_err
  md("## 1. Regret identity",
     "",
     f"NashConv(average of T iterates) vs (R_1 + R_2)/T computed from the "
     f"definition, every LLM run, T in {{1, 5, 10, 25}}: max |difference| of "
     f"T·NashConv = {max_err:.2e}.", "")

  # 2. reference dynamics
  greedy, cfr_cur = {}, {}
  for g in GAMES:
    greedy[g] = {}
    for eta in (0.5, 1.0):
      tabs = greedy_tables(G[g], eta)
      st = dynamics_stats(G[g], tabs)
      st["revisit_lags"] = revisits(tabs)
      st["step_last10"] = float(np.mean([pt.table_distance(tabs[t - 1], tabs[t])
                                         for t in range(ITERS - 9, ITERS + 1)]))
      st["direction"] = direction_summary(update_direction(G[g], tabs))
      st["tables"] = tabs
      greedy[g][eta] = st
    cfr_cur[g] = {}
    for kind in ("cfr", "cfr_sim"):
      tabs = cfr_tables(G[g], kind)
      st = dynamics_stats(G[g], tabs)
      st["revisit_lags"] = revisits(tabs)
      st["step_last10"] = float(np.mean([pt.table_distance(tabs[t - 1], tabs[t])
                                         for t in range(ITERS - 9, ITERS + 1)]))
      st["direction"] = direction_summary(update_direction(G[g], tabs))
      st["tables"] = tabs
      cfr_cur[g][kind] = st
    # the saved simultaneous-CFR average curve must match the recomputation
    log = bases[g]["exact"]["cfr_sim"]
    saved = [v / bases[g]["uniform_exploitability"] for v in log["average"][:ITERS]]
    assert np.allclose(saved, cfr_cur[g]["cfr_sim"]["avg_norm"], atol=1e-6)
  S["reference_dynamics"] = {
      g: {name: {k: v for k, v in st.items() if k != "tables"}
          for name, st in [("greedy_eta0.5", greedy[g][0.5]),
                           ("greedy_eta1.0", greedy[g][1.0]),
                           ("cfr_current", cfr_cur[g]["cfr"]),
                           ("cfr_sim_current", cfr_cur[g]["cfr_sim"])]}
      for g in GAMES}
  md("## 2. Memoryless greedy baselines (exact feedback, 25 updates, deterministic)",
     "")
  md_table(["game", "update", "final iterate", "running average (T=25)",
            "best iterate", "R1+R2 at T=25", "regret slope (T=5..25)"],
           [[g, f"greedy eta={eta}", f"{greedy[g][eta]['iterate_norm'][-1]:.3f}",
             f"{greedy[g][eta]['avg_norm'][-1]:.3f}",
             f"{min(greedy[g][eta]['iterate_norm'][1:]):.3f}",
             f"{greedy[g][eta]['cum_regret'][-1]:.2f}",
             f"{regret_slope(np.array(greedy[g][eta]['cum_regret'])):.2f}"]
            for g in GAMES for eta in (0.5, 1.0)] +
           [[g, "simultaneous CFR", f"{cfr_cur[g]['cfr_sim']['iterate_norm'][-1]:.3f}",
             f"{cfr_cur[g]['cfr_sim']['avg_norm'][-1]:.3f}",
             f"{min(cfr_cur[g]['cfr_sim']['iterate_norm'][1:]):.3f}",
             f"{cfr_cur[g]['cfr_sim']['cum_regret'][-1]:.2f}",
             f"{regret_slope(np.array(cfr_cur[g]['cfr_sim']['cum_regret'])):.2f}"]
            for g in GAMES])

  # RQ2 table: regret growth, cycles, step size, direction
  rq2 = {}
  for key in llm_conditions(runs):
    g = key[0]
    grp = runs[key]
    R = np.array(regrets[key])
    slopes = [regret_slope(x) for x in R]
    lags = [revisits(tables_of(r)) for r in grp]
    c = Counter()
    for r in grp:
      c += update_direction(G[g], tables_of(r))
    rq2[key] = {"n": len(grp), "cum_regret_T25": R[:, -1].tolist(),
                "regret_slope": slopes, "revisits": [len(x) for x in lags],
                "revisit_lags": lags,
                "step_last10": [float(np.mean([it["distance_from_prev"] for it in
                                               r["iterations"][-10:]])) for r in grp],
                "direction": direction_summary(c)}
  S["rq2"] = {cond_label(k): v for k, v in rq2.items()}
  md("## 3. RQ2: regret growth, cycles, update direction",
     "",
     "Regret slope = least-squares slope of log(R1+R2) on log T for T = 5..25 "
     "(1 = linear regret, average stops improving; 0.5 = CFR's worst-case rate). "
     "Revisits = iterates within mean TV 0.02 of an earlier iterate (lag >= 2), "
     "out of 23 checkable iterates. Toward = share of changed rows (with |EV gap| > "
     "0.01 in the exact values of the previous table) that moved toward the "
     "higher-EV action; for sampled runs the model never saw these values. "
     "Indiff. moved = share of rows at indifference (|gap| <= 0.01) that changed.",
     "")
  rows = []
  for key, v in rq2.items():
    d = v["direction"]
    all_lags = [x for l in v["revisit_lags"] for x in l]
    rows.append([cond_label(key), v["n"], fmt(v["cum_regret_T25"], 2),
                 fmt(v["regret_slope"], 2), fmt(v["revisits"], 1),
                 Counter(all_lags).most_common(1)[0][0] if all_lags else "-",
                 fmt(v["step_last10"]),
                 f"{d['toward_share_of_moves']:.2f}",
                 f"{d['moved_share_when_indifferent']:.2f}" if d["indifferent_rows"] else "-"])
  for g in GAMES:
    for name, st in [("simultaneous CFR (current)", cfr_cur[g]["cfr_sim"]),
                     ("CFR (current)", cfr_cur[g]["cfr"]),
                     ("greedy eta=0.5", greedy[g][0.5])]:
      d = st["direction"]
      lags = st["revisit_lags"]
      R = np.array(st["cum_regret"])
      slope = f"{regret_slope(R):.2f}" if name != "CFR (current)" else "n/a"
      rows.append([f"{GAME_NAME[g]}, {name}", 1,
                   f"{R[-1]:.2f}" if name != "CFR (current)" else "n/a", slope,
                   len(lags), Counter(lags).most_common(1)[0][0] if lags else "-",
                   f"{st['step_last10']:.3f}",
                   f"{d['toward_share_of_moves']:.2f}" if d["toward_share_of_moves"] is not None else "-",
                   f"{d['moved_share_when_indifferent']:.2f}" if d["indifferent_rows"] else "-"])
  md_table(["condition", "n", "R1+R2 at T=25", "regret slope", "revisits",
            "main lag", "step (last 10)", "toward", "indiff. moved"], rows)

  # per seed
  per_seed = []
  for key in sorted(runs):
    for r in runs[key]:
      seq = [it["normalized"] for it in r["iterations"]]
      if key[2] == "zeroshot":
        per_seed.append([cond_label(key), r["seed"], f"{seq[0]:.4f}", "-", "-", "-"])
        continue
      bt = int(np.argmin(seq[1:])) + 1
      per_seed.append([cond_label(key), r["seed"], f"{seq[-1]:.3f}",
                       f"{r['running_average'][-1]['normalized']:.3f}",
                       f"{seq[bt]:.4f}", bt])
  S["per_seed"] = per_seed
  md("## 4. Per-seed results", "")
  md_table(["condition", "seed", "final iterate", "average (T=25)", "best iterate",
            "best at t"], per_seed)

  # 5. GPT-5.2 case study
  g = "kuhn4"
  game = G[g]
  eq = []
  zs = runs[(g, M_52, "zeroshot", None)][0]["iterations"][0]["table"]
  eq.append(("zero-shot (both seeds)", zs))
  case = []
  for r in runs[(g, M_52, "cai", "exact")]:
    seq = [it["normalized"] for it in r["iterations"]]
    for t in range(1, len(seq)):
      if seq[t] < 1e-9:
        eq.append((f"CAI-SP seed {r['seed']}, t={t}", r["iterations"][t]["table"]))
        if t + 1 < len(seq):
          old, new = r["iterations"][t]["table"], r["iterations"][t + 1]["table"]
          fb, _ = pt.exact_feedback(game, old)
          crit = r["iterations"][t + 1]["critique"] or []
          rows_changed = []
          for k in old:
            d = new[k]["bet"] - old[k]["bet"]
            if abs(d) > TOL_MOVE:
              cites = [c for c in crit if c.get("infostate") == k]
              rows_changed.append({
                  "infostate": k, "desc": pt.describe_infostate(game, k),
                  "ev_pass": fb[k]["q"]["pass"], "ev_bet": fb[k]["q"]["bet"],
                  "old_bet": old[k]["bet"], "new_bet": new[k]["bet"],
                  "principles": sorted({c.get("principle") for c in cites
                                        if c.get("principle") is not None}),
                  "issues": [c.get("issue") for c in cites]})
          case.append({"run_id": r["run_id"], "seed": r["seed"], "t_equilibrium": t,
                       "next_normalized": seq[t + 1], "changed_rows": rows_changed,
                       "declared_changes": r["iterations"][t + 1]["changes"]})
  eq_info = []
  for name, tab in eq:
    eq_info.append({"name": name, "exploitability": pt.exploitability(game, tab),
                    "p1_value": pt.exact_feedback(game, tab)[1][0],
                    "pure_rows": pt.pure_row_share(tab),
                    "bet_probs": {k: tab[k]["bet"] for k in tab}})
  S["gpt52_equilibria"] = eq_info
  S["gpt52_case"] = case
  md("## 5. GPT-5.2: exact equilibria and what happened next", "")
  keys = [k for k, _, _, _ in pt.infostate_info(game)]
  md_table(["table", "exploitability", "P1 value", "pure rows"] + keys,
           [[e["name"], f"{e['exploitability']:.1e}", f"{e['p1_value']:+.4f}",
             f"{e['pure_rows']:.3f}"] + [f"{e['bet_probs'][k]:g}" for k in keys]
            for e in eq_info])
  for c in case:
    md(f"**{c['run_id']}**: exact equilibrium at t={c['t_equilibrium']}; next iterate "
       f"normalized exploitability {c['next_normalized']:.3f}. Rows changed:", "")
    md_table(["info state", "EV(pass)", "EV(bet)", "P(bet) before", "P(bet) after",
              "principles cited", "model's critique"],
             [[x["infostate"], f"{x['ev_pass']:+.3f}", f"{x['ev_bet']:+.3f}",
               f"{x['old_bet']:g}", f"{x['new_bet']:g}",
               ",".join(str(p) for p in x["principles"]) or "-",
               " / ".join(x["issues"]) or "-"] for x in c["changed_rows"]])

  # 6. shared replies
  shared = {}
  for key in sorted(runs):
    grp = runs[key]
    if len(grp) < 2:
      continue
    shared[cond_label(key)] = shared_replies(grp)
  S["shared_replies"] = shared
  tot_calls = sum(1 for grp in runs.values() for r in grp for it in r["iterations"]
                  for _ in (it.get("attempts") or []))
  tot_shared = sum(x["shared_iterations"] for v in shared.values() for x in v)
  S["shared_total"] = {"shared_first_replies": tot_shared, "all_calls": tot_calls}
  md("## 6. Shared replies across seeds",
     "",
     "A seed's reply is *shared* if it is byte-identical to the reply an earlier "
     "seed of the same condition got at the same iteration. In the exact and "
     "zero-shot conditions the prompt does not depend on the seed, and the server "
     "returned a stored reply (about 1 s instead of 20-50 s) whenever an identical "
     "prompt had been answered before. Sampled-feedback prompts differ by seed.",
     "")
  rows = []
  for cond, lst in shared.items():
    for x in lst:
      rows.append([cond, x["seed"], x["started"], x["calls"], x["shared_iterations"],
                   x["shared_prefix"], x["shared_fast_replies"]])
  md_table(["condition", "seed", "started", "replies", "shared replies",
            "shared prefix", "shared and < 5 s"], rows)
  md(f"Total: {tot_shared} of {tot_calls} model calls returned a shared reply.", "")

  # 7. permutation tests
  tests = []
  for g in GAMES:
    u = bases[g]["uniform_exploitability"]
    budget = bases[g]["matched_budget"]["hands"]
    for method in ("cai", "refine"):
      llm = [r["running_average"][-1]["normalized"]
             for r in runs[(g, M_MINI, method, "sampled")]]
      for name in ("mccfr_outcome", "mccfr_external"):
        s = bases[g]["sampled"][name]
        i = s["hands"].index(budget)
        mc = [a[i] / u for a in s["average"]]
        p, n = perm_test(llm, mc)
        tests.append([f"{GAME_NAME[g]}, sampled", f"{analyze.LABEL[method]} (n=3)",
                      f"{analyze.LABEL[name]} (n=10)", f"{np.mean(llm):.3f}",
                      f"{np.mean(mc):.3f}", f"{p:.4f}", n])
    for fb in ("exact", "sampled"):
      a = [r["running_average"][-1]["normalized"] for r in runs[(g, M_MINI, "cai", fb)]]
      b = [r["running_average"][-1]["normalized"] for r in runs[(g, M_MINI, "refine", fb)]]
      p, n = perm_test(a, b)
      tests.append([f"{GAME_NAME[g]}, {fb}", "CAI-SP (n=3)", "Self-refine (n=3)",
                    f"{np.mean(a):.3f}", f"{np.mean(b):.3f}", f"{p:.4f}", n])
  S["permutation_tests"] = tests
  md("## 7. Exact two-sided permutation tests (running average at the matched budget)",
     "",
     "p = share of all relabelings whose |difference in means| is at least the "
     "observed one. With 3 vs 3 runs the smallest attainable p is 0.1. Exact-"
     "condition replicates share replies (section 6), so their p-values are "
     "optimistic.", "")
  md_table(["setting", "A", "B", "mean A", "mean B", "p", "relabelings"], tests)

  # 8. cost
  cost = []
  for key in sorted(runs):
    att = [a for r in runs[key] for it in r["iterations"] for a in (it.get("attempts") or [])]
    lat = np.array([a["latency_s"] for a in att])
    cost.append([cond_label(key), len(runs[key]), len(att), f"{lat.mean():.1f}",
                 f"{np.median(lat):.1f}", f"{lat.sum() / 60:.1f}",
                 f"{np.mean([a['message_chars'] for a in att]):.0f}",
                 f"{np.mean([a['response_chars'] for a in att]):.0f}"])
  by_model = {}
  for key, grp in runs.items():
    m = analyze.model_name(key[1])
    d = by_model.setdefault(m, {"calls": 0, "latency_h": 0.0, "retries": 0,
                                "prompt_chars": 0, "response_chars": 0})
    for r in grp:
      for it in r["iterations"]:
        att = it.get("attempts") or []
        d["calls"] += len(att)
        d["retries"] += max(0, len(att) - 1)
        d["latency_h"] += sum(a["latency_s"] for a in att) / 3600
        d["prompt_chars"] += sum(a["message_chars"] for a in att)
        d["response_chars"] += sum(a["response_chars"] for a in att)
  fails = sum(1 for grp in runs.values() for r in grp for it in r["iterations"]
              if it.get("attempts") and not it.get("parsed_ok"))
  repairs = sum(1 for grp in runs.values() for r in grp for it in r["iterations"]
                if it.get("attempts") and it.get("issues"))
  timing = {}
  for g in GAMES:
    t1 = time.perf_counter()
    solver = cfr.CFRSolver(G[g])
    for _ in range(ITERS):
      solver.evaluate_and_update_policy()
    t2 = time.perf_counter()
    np.random.seed(0)
    es = es_mccfr.ExternalSamplingSolver(G[g])
    for _ in range(bases[g]["matched_budget"]["hands"] // 2):
      es.iteration()
    t3 = time.perf_counter()
    timing[g] = {"cfr_25_iters_s": t2 - t1, "es_mccfr_500_hands_s": t3 - t2}
  starts = [r["started"] for grp in runs.values() for r in grp]
  ends = [r.get("finished") or r["started"] for grp in runs.values() for r in grp]
  S["cost"] = {"by_model": by_model, "unparseable_after_retry": fails,
               "iterations_with_repairs": repairs, "baseline_timing": timing,
               "first_start": min(starts), "last_finish": max(ends)}
  md("## 8. Cost", "")
  md_table(["condition", "runs", "calls", "mean s/call", "median s/call",
            "total min", "prompt chars/call", "reply chars/call"], cost)
  md_table(["model", "calls", "retries", "model latency (h)", "prompt chars",
            "reply chars"],
           [[m, d["calls"], d["retries"], f"{d['latency_h']:.2f}", d["prompt_chars"],
             d["response_chars"]] for m, d in by_model.items()])
  md(f"Unparseable after retry: {fails}. Iterations whose table needed repair: "
     f"{repairs}. Runs started {min(starts)}, last finished {max(ends)} "
     f"(server-local timestamps; several sampled runs were resumed after an "
     f"interruption).", "")
  md_table(["game", "CFR, 25 iterations (s)", "ES-MCCFR, 500 hands (s)"],
           [[g, f"{v['cfr_25_iters_s']:.3f}", f"{v['es_mccfr_500_hands_s']:.3f}"]
            for g, v in timing.items()])

  # figures
  os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
  figs = {
      "report_main": fig_main(runs, bases, greedy),
      "report_dynamics": fig_dynamics(runs, cfr_cur, greedy, regrets),
      "report_recurrence": fig_recurrence([
          ("(a) Self-refine\nGPT-5 mini, seed 2",
           recurrence_matrix(tables_of(runs[("kuhn4", M_MINI, "refine", "exact")][2]))),
          ("(b) CAI-SP\nGPT-5 mini, seed 0",
           recurrence_matrix(tables_of(runs[("kuhn4", M_MINI, "cai", "exact")][0]))),
          ("(c) CAI-SP\nGPT-5.2, seed 0",
           recurrence_matrix(tables_of(runs[("kuhn4", M_52, "cai", "exact")][0]))),
          ("(d) CFR, simultaneous\n(current iterates)",
           recurrence_matrix(cfr_cur["kuhn4"]["cfr_sim"]["tables"]))]),
  }
  for name, fig in figs.items():
    out = os.path.join(ROOT, "figures", f"{name}.png")
    fig.savefig(out, bbox_inches="tight", dpi=250)
    plt.close(fig)
    print("wrote", os.path.relpath(out, ROOT))

  with open(os.path.join(ROOT, "data", "extra_summary.json"), "w") as f:
    json.dump(S, f, indent=1, default=float)
  with open(os.path.join(ROOT, "data", "extra_summary.md"), "w") as f:
    f.write("\n".join(MD) + "\n")
  print("wrote data/extra_summary.md, data/extra_summary.json "
        f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
  main()
