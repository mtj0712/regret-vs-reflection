# Checks that the API handles several calls at once.

import argparse
import concurrent.futures as cf
import re
import sys
import time

import selfplay


def ask(model, i):
  t0 = time.time()
  reply = selfplay.ask_model(
      model, f"Reply with only the number {i}, nothing else.", {}, None)
  return reply, time.time() - t0


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--models", nargs="+", default=list(selfplay.API_MODELS),
                  choices=selfplay.API_MODELS)
  ap.add_argument("--calls", type=int, default=6)
  args = ap.parse_args()

  all_ok = True
  for model in args.models:
    reply, single = ask(model, 0)
    print(f"\n{model}: one call alone took {single:.1f}s, reply {reply.strip()[:40]!r}")
    t0 = time.time()
    results = {}
    with cf.ThreadPoolExecutor(args.calls) as ex:
      futs = {ex.submit(ask, model, i): i for i in range(1, args.calls + 1)}
      for f in cf.as_completed(futs):
        i = futs[f]
        try:
          results[i] = f.result()
        except Exception as e:  # pylint: disable=broad-except
          results[i] = (f"ERROR {type(e).__name__}: {e}", 0.0)
    wall = time.time() - t0
    def wrong(i, r):  # own number missing, or another call's number present
      nums = set(re.findall(r"\d+", r))
      others = {str(j) for j in range(args.calls + 1)} - {str(i)}
      return str(i) not in nums or bool(nums & others)
    bad = {i: r for i, (r, _) in results.items() if wrong(i, r)}
    side_by_side = sum(s for _, s in results.values()) / wall if wall else 0
    print(f"{args.calls} calls at once: {len(bad)} wrong, missing or failed; "
          f"took {wall:.1f}s; about {side_by_side:.1f} ran side by side")
    for i, r in sorted(bad.items()):
      print(f"  call {i}: {r.strip()[:120]!r}")
    all_ok &= not bad

  if all_ok:
    print("\nOK: the API function handles parallel calls.")
  else:
    print("\nProblem: fix the API function, or lower --workers if the errors "
          "are rate limits (HTTP 429).")
  sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
  main()
