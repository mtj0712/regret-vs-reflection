# CFR, CFR+ and MCCFR baselines with exact exploitability.

import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import sys
import time

import numpy as np
from open_spiel.python.algorithms import cfr
from open_spiel.python.algorithms import external_sampling_mccfr as es_mccfr
from open_spiel.python.algorithms import outcome_sampling_mccfr as os_mccfr

import games
import policy_tools as pt


def checkpoints(total, dense_upto, n_log=40):
  pts = set(range(1, min(dense_upto, total) + 1))
  pts |= set(np.unique(np.geomspace(1, total, n_log).astype(int)).tolist())
  pts.add(total)
  return sorted(pts)


def run_full_cfr(game, name, iters, dense_upto, keep_tables_at):
  if name == "cfr":
    solver = cfr.CFRSolver(game)
  elif name == "cfr_plus":
    solver = cfr.CFRPlusSolver(game)
  elif name == "cfr_sim":
    solver = cfr._CFRSolver(  # pylint: disable=protected-access
        game, regret_matching_plus=False, alternating_updates=False,
        linear_averaging=False)
  else:
    raise ValueError(name)
  cps = set(checkpoints(iters, dense_upto))
  log = {"iter": [], "current": [], "average": []}
  tables = {}
  for t in range(1, iters + 1):
    solver.evaluate_and_update_policy()
    if t in cps:
      log["iter"].append(t)
      log["current"].append(pt.exploitability(game, solver.current_policy()))
      log["average"].append(pt.exploitability(game, solver.average_policy()))
    if t in keep_tables_at:
      tables[f"{name}_average_T{t}"] = pt.policy_to_table(
          game, solver.average_policy())
      tables[f"{name}_current_T{t}"] = pt.policy_to_table(
          game, solver.current_policy())
  return log, tables


def mccfr_tables(game, solver):
  # (current, average) tables of an OpenSpiel Python MCCFR solver.
  avg = pt.policy_to_table(game, solver.average_policy())
  cur = {}
  for k, _, la, names in pt.infostate_info(game):
    info = solver._infostates.get(k)  # pylint: disable=protected-access
    if info is None:
      probs = np.ones(len(la)) / len(la)
    else:
      probs = solver._regret_matching(info[0], len(la))  # pylint: disable=protected-access
    cur[k] = {n: float(x) for n, x in zip(names, probs)}
  return cur, avg


def run_mccfr(game, name, total_hands, budget_hands, seed):
  np.random.seed(seed)  # OpenSpiel's Python MCCFR samples with np.random
  solver = (os_mccfr.OutcomeSamplingSolver(game) if name == "mccfr_outcome"
            else es_mccfr.ExternalSamplingSolver(game))
  hands_per_iter = game.num_players()
  iters = max(1, total_hands // hands_per_iter)
  cps = set(checkpoints(iters, dense_upto=0, n_log=40))
  cps.add(max(1, budget_hands // hands_per_iter))
  log = {"hands": [], "current": [], "average": []}
  budget_table = None
  for t in range(1, iters + 1):
    solver.iteration()
    if t in cps:
      cur, avg = mccfr_tables(game, solver)
      log["hands"].append(t * hands_per_iter)
      log["current"].append(pt.exploitability(game, cur))
      log["average"].append(pt.exploitability(game, avg))
      if t == max(1, budget_hands // hands_per_iter):
        budget_table = avg
  return log, budget_table


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--game", default="kuhn")
  ap.add_argument("--iters", type=int, default=1000)
  ap.add_argument("--llm-iters", type=int, default=25)
  ap.add_argument("--hands-per-iter", type=int, default=20)
  ap.add_argument("--mccfr-hands", type=int, default=20000)
  ap.add_argument("--seeds", type=int, default=10)
  ap.add_argument("--out", default="data/baselines")
  args = ap.parse_args()

  game = games.load(args.game)
  budget_hands = args.llm_iters * args.hands_per_iter
  t0 = time.time()
  result = {
      "game": args.game,
      "game_string": str(game),
      "created": datetime.datetime.now().isoformat(timespec="seconds"),
      "open_spiel_version": importlib.metadata.version("open_spiel"),
      "python": platform.python_version(),
      "command": " ".join(sys.argv),
      "exploitability_definition": "OpenSpiel exploitability = NashConv / 2",
      "num_infostates": len(pt.infostate_info(game)),
      "uniform_exploitability": pt.uniform_exploitability(game),
      "matched_budget": {"llm_iters": args.llm_iters,
                         "hands_per_llm_iter": args.hands_per_iter,
                         "hands": budget_hands},
      "exact": {}, "sampled": {}, "tables": {"uniform": pt.uniform_table(game)},
  }

  for name in ["cfr", "cfr_plus", "cfr_sim"]:
    log, tables = run_full_cfr(game, name, args.iters,
                               dense_upto=max(50, 2 * args.llm_iters),
                               keep_tables_at={args.llm_iters, args.iters})
    result["exact"][name] = log
    result["tables"].update(tables)
    print(f"  {name:<15} done ({time.time() - t0:.1f}s)")

  for name in ["mccfr_outcome", "mccfr_external"]:
    runs = []
    for seed in range(args.seeds):
      log, budget_table = run_mccfr(game, name, args.mccfr_hands,
                                    budget_hands, seed)
      runs.append(log)
      if seed == 0:
        result["tables"][f"{name}_average_H{budget_hands}_seed0"] = budget_table
    result["sampled"][name] = {
        "hands": runs[0]["hands"],
        "current": [r["current"] for r in runs],
        "average": [r["average"] for r in runs],
        "seeds": list(range(args.seeds)),
    }
    print(f"  {name:<15} done ({time.time() - t0:.1f}s)")

  os.makedirs(args.out, exist_ok=True)
  path = os.path.join(args.out, f"{args.game}.json")
  with open(path, "w") as f:
    json.dump(result, f, indent=1)

  # summary
  u = result["uniform_exploitability"]
  print(f"\n{args.game}: {result['num_infostates']} info states, uniform "
        f"exploitability {u:.4f} (normalized = 1.000)")
  print(f"\nEXACT feedback (normalized exploitability; lower is better)")
  print(f"  {'method':<16}{'iters':>7}{'current':>10}{'average':>10}")
  for name, log in result["exact"].items():
    for t in sorted({args.llm_iters, args.iters}):
      i = log["iter"].index(t)
      print(f"  {name:<16}{t:>7}{log['current'][i] / u:>10.4f}"
            f"{log['average'][i] / u:>10.4f}")
  print(f"\nSAMPLED feedback (normalized, mean +- sd over {args.seeds} seeds)")
  print(f"  {'method':<16}{'hands':>7}{'average':>18}")
  for name, s in result["sampled"].items():
    for h in sorted({budget_hands, s["hands"][-1]}):
      i = s["hands"].index(h)
      v = np.array([r[i] for r in s["average"]]) / u
      print(f"  {name:<16}{h:>7}{v.mean():>11.4f} +- {v.std():.4f}")
  print(f"\nwrote {path}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
  main()
