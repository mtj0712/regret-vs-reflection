# Runs the experiment grid in parallel (resumable).

import argparse
import concurrent.futures as cf
import itertools
import os
import time
import traceback

import selfplay


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", required=True, choices=selfplay.MODEL_CHOICES)
  ap.add_argument("--games", nargs="+", default=["kuhn", "kuhn4"])
  ap.add_argument("--methods", nargs="+", default=["zeroshot", "cai", "refine"])
  ap.add_argument("--feedbacks", nargs="+", default=["exact", "sampled"])
  ap.add_argument("--seeds", type=int, default=3)
  ap.add_argument("--workers", type=int, default=4)
  ap.add_argument("--iters", type=int, default=25)
  ap.add_argument("--hands", type=int, default=20)
  args = ap.parse_args()

  jobs = []
  for g, m, s in itertools.product(args.games, args.methods, range(args.seeds)):
    for fb in (["exact"] if m == "zeroshot" else args.feedbacks):
      jobs.append(argparse.Namespace(
          game=g, method=m, feedback=fb, model=args.model, seed=s,
          iters=args.iters, hands=args.hands,
          out=os.path.join(selfplay.ROOT, "data", "runs")))
  print(f"{len(jobs)} runs with {args.model}, {args.workers} in parallel")
  t0, failed = time.time(), []
  with cf.ThreadPoolExecutor(args.workers) as ex:
    futs = {ex.submit(selfplay.run, j): j for j in jobs}
    for f in cf.as_completed(futs):
      j = futs[f]
      try:
        f.result()
      except Exception:  # pylint: disable=broad-except
        failed.append(j)
        print(f"FAILED {j.game} {j.method} {j.feedback} s{j.seed}\n"
              f"{traceback.format_exc()}")
  print(f"finished in {(time.time() - t0) / 60:.1f} min; {len(failed)} failed"
        + (" (re-run the same command to resume them)" if failed else ""))


if __name__ == "__main__":
  main()
