# LLM self-play runs: CAI-SP, self-refine and zero-shot.

import argparse
import datetime
import json
import os
import re
import time

import numpy as np
import openai

import games
import policy_tools as pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Models


API_MODELS = ("protected.gpt-5-mini", "protected.gpt-5.2")
MODEL_CHOICES = API_MODELS + ("mock",)


client = openai.OpenAI(
    base_url="https://chat-api.tamu.ai/api",
    api_key=os.environ["TAMU_API_KEY"],
    max_retries=5
)

def api_call(message: str, model: str) -> str:
  with client.chat.completions.create(
      model=model,
      messages=[{"role": "user", "content": message}],
      reasoning_effort="medium",
      stream=True,
  ) as response:
    raw_text = ""
    for chunk in response:
      if not chunk.choices:
        continue
      delta = chunk.choices[0].delta
      if delta is not None and delta.content:
        raw_text += delta.content
  return raw_text


def mock_reply(context, rng):
  # Free stand-in for testing the pipeline end to end (never calls the API).
  table = context.get("table")
  fb = context.get("exact")
  if table is None:
    return json.dumps({"strategy": context["uniform"]})
  new, changes = {}, []
  for k, row in table.items():
    names = list(row)
    p = np.array([row[n] for n in names])
    if fb is not None and fb[k]["q"] is not None:
      target = np.zeros(len(names))
      target[int(np.argmax([fb[k]["q"][n] for n in names]))] = 1.0
      p2 = 0.5 * p + 0.5 * target
    else:
      p2 = np.clip(p + rng.normal(0, 0.1, len(names)), 0.01, None)
      p2 /= p2.sum()
    new[k] = {n: round(float(x), 4) for n, x in zip(names, p2)}
    j = int(np.argmax(p2 - p))
    if p2[j] - p[j] > 0.01:
      changes.append({"infostate": k, "action": names[j],
                      "direction": "increase"})
  out = {"critique": [{"principle": 1, "infostate": "-", "issue": "mock"}],
         "changes": changes, "strategy": new}
  return "```json\n" + json.dumps(out) + "\n```"


def ask_model(model, message, context, rng):
  # The one place a model is asked something; returns the reply text.
  if model == "mock":
    return mock_reply(context, rng)
  return api_call(message, model)


# Prompts

SYSTEM = (
    "You are a game-theory agent improving a poker strategy through self-play. "
    "You control BOTH seats (P1 and P2) of a two-player zero-sum game. The "
    "goal is a strategy table that cannot be exploited, i.e. an approximate "
    "Nash equilibrium. Probabilities in every row must be between 0 and 1 and "
    "sum to 1.")


def load_constitution():
  with open(os.path.join(ROOT, "constitution.md")) as f:
    return f.read().strip()


def table_rows_text(game):
  lines = []
  for k, _, _, _ in pt.infostate_info(game):
    lines.append(f'  "{k}": {pt.describe_infostate(game, k)}')
  return "\n".join(lines)


def exact_feedback_text(game, fb):
  lines = ["key   | reach  | EV(pass) | EV(bet) | EV(current mix)"]
  for k, _, _, _ in pt.infostate_info(game):
    f = fb[k]
    if f["q"] is None:
      lines.append(f"{k:<5} | 0      | not reached under the current tables")
    else:
      lines.append(f"{k:<5} | {f['reach']:.3f}  | {f['q']['pass']:+.3f}   | "
                   f"{f['q']['bet']:+.3f}  | {f['value']:+.3f}")
  return (
      "Exact values computed from the current table in both seats. reach = "
      "probability that the deal and the opponent's play lead to this info "
      "state. EV(a) = your expected payoff in chips, given you are in this "
      "info state, if you take action a now and both seats follow the current "
      "table afterwards.\n" + "\n".join(lines))


def sampled_feedback_text(game, hands):
  net = sum(h["returns"][0] for h in hands)
  lines = [f"Hand {i + 1}: {pt.describe_hand(game, h)}"
           for i, h in enumerate(hands)]
  return (f"{len(hands)} hands of self-play with the current table in both "
          f"seats (P1 net {net:+g} chips):\n" + "\n".join(lines))


OUTPUT_SPEC_LOOP = (
    "Return ONLY one JSON object, no other text:\n"
    '{"critique": [{"principle": <number or null>, "infostate": "<key>", '
    '"issue": "<one sentence citing the feedback>"}],\n'
    ' "changes": [{"infostate": "<key>", "action": "pass|bet", '
    '"direction": "increase|decrease"}],\n'
    ' "strategy": {"<key>": {"pass": <p>, "bet": <p>}, ... every key ...}}')


def build_prompt(game, method, t, iters, table, feedback_text, constitution):
  # The complete message sent to the model, as one string.
  parts = [f"{SYSTEM}\n\n",
           f"GAME RULES\n{pt.rules_text(game)}\n\n",
           f"STRATEGY TABLE: one row per information state. Key = your card "
           f"(0 = lowest) followed by the betting so far (p = pass, b = bet).\n"
           f"{table_rows_text(game)}\n\n"]
  if method == "zeroshot":
    parts.append("TASK\nWrite a complete strategy table for both seats that "
                 "cannot be exploited.\nReturn ONLY one JSON object, no other "
                 'text:\n{"strategy": {"<key>": {"pass": <p>, "bet": <p>}, '
                 "... every key ...}}")
    return "".join(parts)
  if method == "cai":
    parts.append(f"CONSTITUTION (judge the strategy against each principle)\n"
                 f"{constitution}\n\n")
  parts.append(f"CURRENT STRATEGY (iteration {t} of {iters})\n"
               f"{json.dumps(table)}\n\n")
  parts.append(f"FEEDBACK\n{feedback_text}\n\n")
  if method == "cai":
    task = ("TASK\n1. Critique: for each principle, list concrete violations "
            "in the current table, citing info states and feedback numbers.\n"
            "2. Revise: write a complete new table that fixes them.\n")
  else:
    task = ("TASK\n1. Critique: list what is wrong with the current table, "
            "citing info states and feedback numbers.\n"
            "2. Revise: write a complete new table that improves it.\n")
  parts.append(task + OUTPUT_SPEC_LOOP)
  return "".join(parts)


# Parsing and scoring


def parse_response(text, game):
  # Returns (obj, error); accepts fenced or bare JSON.
  candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
  if "{" in text:
    candidates.append(text[text.index("{"):text.rindex("}") + 1])
  keys = {k for k, _, _, _ in pt.infostate_info(game)}
  last_err = "no JSON object found"
  for c in candidates:
    try:
      obj = json.loads(c)
    except json.JSONDecodeError as e:
      last_err = f"JSON error: {e}"
      continue
    if isinstance(obj, dict) and isinstance(obj.get("strategy"), dict):
      return obj, None
    if isinstance(obj, dict) and keys & set(obj):  # bare table
      return {"strategy": obj, "critique": [], "changes": []}, None
    last_err = "JSON has no 'strategy' table"
  return None, last_err


def faithfulness(changes, old, new, tol=0.005):
  # Share of declared changes that actually happened (None if none declared).
  if not isinstance(changes, list) or not changes:
    return None
  hit = total = 0
  for c in changes:
    try:
      k, a, d = c["infostate"], str(c["action"]).lower(), c["direction"]
      delta = new[k][a] - old[k][a]
    except (KeyError, TypeError):
      continue
    total += 1
    hit += (delta > tol) if d == "increase" else (delta < -tol)
  return hit / total if total else None


def score(game, table):
  e = pt.exploitability(game, table)
  return {"exploitability": e,
          "normalized": e / pt.uniform_exploitability(game),
          "dominated_mass": pt.dominated_mass(game, table)}


# Run


def run_id(args):
  model = re.sub(r"[^A-Za-z0-9.-]+", "-", args.model)
  fb = "none" if args.method == "zeroshot" else args.feedback
  return f"{args.game}_{args.method}_{fb}_{model}_s{args.seed}"


def call_with_retry(model, prompt, context, game, rng, retries=1):
  # Ask the model; if the reply has no usable JSON, ask once more.
  attempts = []
  message = prompt
  for _ in range(retries + 1):
    t0 = time.time()
    text = ask_model(model, message, context, rng)
    latency = time.time() - t0
    obj, err = parse_response(text, game)
    attempt = {"response": text, "latency_s": latency,
               "message_chars": len(message), "response_chars": len(text),
               "parse_error": err}
    if message != prompt:
      attempt["message"] = message
    attempts.append(attempt)
    if obj is not None:
      return obj, attempts
    message = (f"{prompt}\n\nYOUR PREVIOUS REPLY\n{text}\n\nThat reply could "
               f"not be used ({err}). Reply again with ONLY the JSON object "
               "in the required format.")
  return None, attempts


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--game", default="kuhn")
  ap.add_argument("--method", default="cai", choices=["cai", "refine", "zeroshot"])
  ap.add_argument("--feedback", default="exact", choices=["exact", "sampled"])
  ap.add_argument("--model", default="mock", choices=MODEL_CHOICES)
  ap.add_argument("--iters", type=int, default=25)
  ap.add_argument("--hands", type=int, default=20)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--out", default=os.path.join(ROOT, "data", "runs"))
  run(ap.parse_args())


def run(args):
  if args.model not in MODEL_CHOICES:
    raise ValueError(f"--model must be one of {MODEL_CHOICES}, got {args.model!r}")
  game = games.load(args.game)
  mock_rng = np.random.default_rng(args.seed)  # used only by the mock
  os.makedirs(args.out, exist_ok=True)
  path = os.path.join(args.out, run_id(args) + ".json")
  constitution = load_constitution() if args.method == "cai" else None

  if os.path.exists(path):
    with open(path) as f:
      rec = json.load(f)
    if rec.get("done"):
      print(f"skip (done): {path}")
      return path
    print(f"resume from iteration {len(rec['iterations'])}: {path}")
  else:
    rec = {"run_id": run_id(args), "game": args.game, "game_string": str(game),
           "method": args.method,
           "feedback": None if args.method == "zeroshot" else args.feedback,
           "model": args.model, "seed": args.seed, "iters": args.iters,
           "hands_per_iter": args.hands if args.feedback == "sampled" else None,
           "constitution": constitution,
           "started": datetime.datetime.now().isoformat(timespec="seconds"),
           "uniform_exploitability": pt.uniform_exploitability(game),
           "iterations": []}

  def save():
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
      json.dump(rec, f, indent=1)
    os.replace(tmp, path)

  uniform = pt.uniform_table(game)

  if args.method == "zeroshot":
    prompt = build_prompt(game, "zeroshot", 0, 0, None, None, None)
    obj, attempts = call_with_retry(args.model, prompt, {"uniform": uniform},
                                    game, mock_rng)
    if obj is None:
      table, issues = uniform, ["unparseable after retry -> uniform"]
    else:
      tp_, issues = pt.table_to_policy(game, obj["strategy"])
      table = pt.policy_to_table(game, tp_)
    rec["iterations"].append({"t": 0, "prompt": prompt, "attempts": attempts,
                              "parsed_ok": obj is not None, "issues": issues,
                              "table": table, **score(game, table)})
    rec["done"] = True
    save()
    print(f"{rec['run_id']}: normalized exploitability "
          f"{rec['iterations'][0]['normalized']:.3f}")
    return path

  rng = np.random.default_rng(1000 + args.seed)
  if not rec["iterations"]:
    rec["iterations"].append({"t": 0, "table": uniform, "note": "start = uniform",
                              **score(game, uniform)})
    save()
  if rec["iterations"][-1].get("rng_state"):  # resumed run: same future hands
    rng.bit_generator.state = rec["iterations"][-1]["rng_state"]

  while len(rec["iterations"]) <= args.iters:
    t = len(rec["iterations"])
    table = rec["iterations"][-1]["table"]
    exact, hands = None, None
    if args.feedback == "exact":
      exact, _ = pt.exact_feedback(game, table)
      fb_text = exact_feedback_text(game, exact)
    else:
      hands = pt.sample_hands(game, table, args.hands, rng)
      fb_text = sampled_feedback_text(game, hands)
    prompt = build_prompt(game, args.method, t, args.iters, table, fb_text,
                          constitution)
    ctx = {"table": table, "exact": exact, "uniform": uniform}
    obj, attempts = call_with_retry(args.model, prompt, ctx, game, mock_rng)
    if obj is None:
      new, issues = table, ["unparseable after retry -> kept previous table"]
    else:
      tp_, issues = pt.table_to_policy(game, obj["strategy"])
      new = pt.policy_to_table(game, tp_)
    it = {"t": t, "prompt": prompt, "attempts": attempts,
          "hands": hands, "parsed_ok": obj is not None, "issues": issues,
          "critique": (obj or {}).get("critique"),
          "changes": (obj or {}).get("changes"),
          "faithfulness": faithfulness((obj or {}).get("changes"), table, new),
          "table": new, "distance_from_prev": pt.table_distance(table, new),
          "rng_state": rng.bit_generator.state,
          **score(game, new)}
    rec["iterations"].append(it)
    save()
    print(f"{rec['run_id']} t={t:>2} norm.expl={it['normalized']:.3f} "
          f"dist={it['distance_from_prev']:.3f} issues={len(issues)}")

  # Running average the way CFR averages (mirrors OpenSpiel's convention:
  # the average after t updates covers iterates 0..t-1).
  tables = [it["table"] for it in rec["iterations"]]
  avgs = pt.running_averages(game, tables)
  rec["running_average"] = [None] + [
      {"t": t, **score(game, avgs[t - 1])} for t in range(1, len(tables))]
  rec["final_average_table"] = avgs[-2] if len(avgs) > 1 else avgs[-1]
  rec["done"] = True
  rec["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
  save()
  print(f"done: {path}")
  return path


if __name__ == "__main__":
  main()
