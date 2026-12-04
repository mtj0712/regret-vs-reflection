# Per-run numbers behind data/summary.md (saved runs only, no API calls).

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
  pattern = sys.argv[1] if len(sys.argv) > 1 else ""
  for path in sorted(glob.glob(os.path.join(ROOT, "data", "runs", "*.json"))):
    name = os.path.basename(path)[:-5]
    if pattern not in name:
      continue
    with open(path) as f:
      r = json.load(f)
    if not r.get("done"):
      print(f"{name:<46} not finished")
      continue
    seq = [it["normalized"] for it in r["iterations"]]
    if r["method"] == "zeroshot":
      print(f"{name:<46} zero-shot {seq[0]:.4f}")
      continue
    best_t = min(range(1, len(seq)), key=seq.__getitem__)
    avg = r["running_average"][-1]["normalized"]
    print(f"{name:<46} final {seq[-1]:.3f}  average {avg:.3f}  "
          f"best {seq[best_t]:.4f} at t={best_t}")
    print("    iterates t=1..: " + " ".join(f"{v:.2f}" for v in seq[1:]))


if __name__ == "__main__":
  main()
