# Figures and summary tables from saved runs (no API calls).

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from open_spiel.python.algorithms import cfr  # noqa: E402

import games  # noqa: E402
import policy_tools as pt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Categorical slots in fixed order (validated light-mode set); colour follows
# the role in each figure: LLM CAI-SP, LLM self-refine, then the baselines.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
MODEL_NAMES = {"protected.gpt-5-mini": "GPT-5 mini", "protected.o3": "o3"}


def model_name(model):
  # Readable model name for titles, tables and file names.
  if model in MODEL_NAMES:
    return MODEL_NAMES[model]
  name = model.split(".", 1)[1] if model.startswith("protected.") else model
  return re.sub(r"^gpt", "GPT", name).replace("-mini", " mini")


LABEL = {"cai": "CAI-SP (LLM)", "refine": "Self-refine (LLM)",
         "cfr": "CFR", "cfr_plus": "CFR+", "cfr_sim": "CFR, simultaneous",
         "mccfr_outcome": "MCCFR, outcome sampling",
         "mccfr_external": "MCCFR, external sampling"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
    "lines.linewidth": 1.8})


def load_runs(models, iters):
  runs = defaultdict(list)  # (game, model, method, feedback) -> [run]
  for path in sorted(glob.glob(os.path.join(ROOT, "data", "runs", "*.json"))):
    with open(path) as f:
      r = json.load(f)
    if not r.get("done") or (models and r["model"] not in models):
      continue
    if r["method"] != "zeroshot" and r.get("iters") != iters:
      print(f"skipping {os.path.basename(path)}: {r.get('iters')} iterations")
      continue
    runs[(r["game"], r["model"], r["method"], r["feedback"])].append(r)
  return runs


def curves(group):
  # Arrays [seed, t] of iterate and running-average normalized exploitability.
  it = np.array([[x["normalized"] for x in r["iterations"]] for r in group])
  avg = np.array([[np.nan] + [a["normalized"] for a in r["running_average"][1:]]
                  for r in group])
  return it, avg


FLOOR = 0.005  # log-scale floor: an exact equilibrium (0) is drawn at the edge


def style(ax, title, xlabel):
  ax.set_title(title, loc="left", fontsize=11, color=TEXT)
  ax.set_xlabel(xlabel)
  ax.set_ylabel("Normalized exploitability (log scale)")
  ax.set_yscale("log")
  ticks = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
  lo, hi = ax.get_ylim()
  lo, hi = max(lo, FLOOR), max(hi, 1.15)
  ax.set_ylim(lo, hi)
  ax.set_yticks([t for t in ticks if lo <= t <= hi])
  ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
      lambda v, _: f"{v:g}"))
  ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
  ax.axhline(1.0, color=REF, lw=1, ls=":", label="uniform random")


def plot_llm(ax, group, color, label, x_scale=1.0):
  it, avg = curves(group)
  t = np.arange(it.shape[1]) * x_scale
  ax.plot(t, it.mean(0), color=color, ls="--", lw=1.4)
  ax.plot(t[1:], avg[:, 1:].mean(0), color=color,
          label=f"{label} (n={len(group)})")
  if len(group) > 1:
    ax.fill_between(t[1:], avg[:, 1:].min(0), avg[:, 1:].max(0),
                    color=color, alpha=0.15, lw=0)


def zero_shot_line(ax, runs, game, model):
  zs = runs.get((game, model, "zeroshot", None), [])
  if zs:
    v = np.mean([r["iterations"][0]["normalized"] for r in zs])
    label = f"zero-shot LLM, mean {v:.3f} (n={len(zs)})"
    if v < FLOOR:  # log scale cannot show ~0
      label += ",\nshown at the bottom edge"
    ax.axhline(max(v, FLOOR * 1.08), color=TEXT2, lw=1, ls="-.", label=label)


def fig_exact(base, runs, game, model, iters):
  fig, ax = plt.subplots(figsize=(6.4, 4.0))
  u = base["uniform_exploitability"]
  for color, name in zip(C[2:], ["cfr", "cfr_plus", "cfr_sim"]):
    log = base["exact"][name]
    ts = [0] + [t for t in log["iter"] if t <= iters]
    n = len(ts) - 1
    cur = [1.0] + [v / u for v in log["current"][:n]]
    avg = [1.0] + [v / u for v in log["average"][:n]]
    ax.plot(ts, cur, color=color, ls="--", lw=1.4)
    ax.plot(ts, avg, color=color, label=LABEL[name])
  for color, m in zip(C[:2], ["cai", "refine"]):
    g = runs.get((game, model, m, "exact"))
    if g:
      plot_llm(ax, g, color, LABEL[m])
  zero_shot_line(ax, runs, game, model)
  ax.set_xlim(0, iters)
  style(ax, f"{game}: exact action values, equal iterations ({model_name(model)})",
        "Iteration")
  ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8,
            title="solid = running average\ndashed = current iterate",
            title_fontsize=8, alignment="left")
  return fig


def fig_sampled(base, runs, game, model):
  fig, ax = plt.subplots(figsize=(6.4, 4.0))
  u = base["uniform_exploitability"]
  budget = base["matched_budget"]["hands"]
  for color, name in zip(C[2:], ["mccfr_outcome", "mccfr_external"]):
    s = base["sampled"][name]
    h = np.array(s["hands"])
    keep = h <= budget
    avg = np.array(s["average"])[:, keep] / u
    cur = np.array(s["current"])[:, keep] / u
    hx = np.concatenate([[0], h[keep]])
    ax.plot(hx, np.concatenate([[1], cur.mean(0)]), color=color, ls="--", lw=1.4)
    ax.plot(hx, np.concatenate([[1], avg.mean(0)]), color=color,
            label=f"{LABEL[name]} (n={avg.shape[0]})")
    ax.fill_between(h[keep], avg.min(0), avg.max(0), color=color, alpha=0.15,
                    lw=0)
  for color, m in zip(C[:2], ["cai", "refine"]):
    g = runs.get((game, model, m, "sampled"))
    if g:
      plot_llm(ax, g, color, LABEL[m], x_scale=g[0]["hands_per_iter"])
  zero_shot_line(ax, runs, game, model)
  ax.set_xlim(0, budget)
  style(ax, f"{game}: sampled hands, equal hands ({model_name(model)})", "Hands seen")
  ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8,
            title="solid = running average\ndashed = current iterate",
            title_fontsize=8, alignment="left")
  return fig


def cfr_step_distances(game, kind, iters):
  solver = (cfr.CFRSolver(game) if kind == "cfr" else cfr._CFRSolver(  # pylint: disable=protected-access
      game, regret_matching_plus=False, alternating_updates=False,
      linear_averaging=False))
  prev, out = pt.uniform_table(game), []
  for _ in range(iters):
    solver.evaluate_and_update_policy()
    cur = pt.policy_to_table(game, solver.current_policy())
    out.append(pt.table_distance(prev, cur))
    prev = cur
  return out


def fig_cycling(runs, game, model, iters):
  g = games.load(game)
  fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
  for ax, fb in zip(axes, ["exact", "sampled"]):
    for color, m in zip(C[:2], ["cai", "refine"]):
      grp = runs.get((game, model, m, fb))
      if grp:
        d = np.array([[x["distance_from_prev"] for x in r["iterations"][1:]]
                      for r in grp])
        ax.plot(np.arange(1, d.shape[1] + 1), d.mean(0), color=color,
                label=f"{LABEL[m]} (n={len(grp)})")
    if fb == "exact":
      for color, kind in [(C[2], "cfr"), (C[4], "cfr_sim")]:
        ax.plot(np.arange(1, iters + 1), cfr_step_distances(g, kind, iters),
                color=color, label=f"{LABEL[kind]} (current)")
    ax.set_title(f"{fb} feedback", loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel("Iteration")
    if ax.get_legend_handles_labels()[0]:
      ax.legend(fontsize=8)
    else:
      ax.text(0.5, 0.5, f"no {model_name(model)} runs with {fb} feedback",
              transform=ax.transAxes, ha="center", color=TEXT2, fontsize=9)
      ax.set_xlim(0, iters)
  axes[0].set_ylabel("Change from previous iterate\n(mean total variation)")
  fig.suptitle(f"{game}: how much each update moves the strategy "
               f"({model_name(model)})",
               x=0.01, ha="left", fontsize=11, color=TEXT)
  fig.tight_layout()
  return fig


def fmt(v):
  v = np.asarray(v, dtype=float)
  v = v[~np.isnan(v)]
  if v.size == 0:
    return ""
  return f"{v.mean():.3f}" + (f" ± {v.std(ddof=1):.3f}" if v.size > 1 else "")


def summary_rows(base, runs, game, model, iters):
  u = base["uniform_exploitability"]
  g = games.load(game)
  rows = []
  zs = runs.get((game, model, "zeroshot", None), [])
  if zs:
    rows.append({"game": game, "model": model_name(model), "method": "zero-shot",
                 "budget": "1 call", "n": len(zs),
                 "iterate": fmt([r["iterations"][0]["normalized"] for r in zs]),
                 "dominated_mass": fmt([r["iterations"][0]["dominated_mass"]
                                        for r in zs]),
                 "pure_rows": fmt([pt.pure_row_share(r["iterations"][0]["table"])
                                   for r in zs])})
  for fb in ["exact", "sampled"]:
    for m in ["cai", "refine"]:
      grp = runs.get((game, model, m, fb))
      if not grp:
        continue
      it, avg = curves(grp)
      calls = [a for r in grp for x in r["iterations"][1:]
               for a in x.get("attempts", [])]
      toks = [a["usage"].get("total_tokens") for a in calls if a.get("usage")]
      lat = [a.get("latency_s") for a in calls]
      faith = [x["faithfulness"] for r in grp for x in r["iterations"][1:]
               if x.get("faithfulness") is not None]
      hp = grp[0].get("hands_per_iter")
      rows.append({
          "game": game, "model": model_name(model), "method": f"{LABEL[m]}, {fb}",
          "budget": f"{iters} it" + (f" = {iters * hp} hands" if hp else ""),
          "n": len(grp), "iterate": fmt(it[:, -1]), "average": fmt(avg[:, -1]),
          "best_iterate": fmt(it[:, 1:].min(1)),
          "dominated_mass": fmt([r["iterations"][-1]["dominated_mass"]
                                 for r in grp]),
          "pure_rows": fmt([pt.pure_row_share(r["iterations"][-1]["table"])
                            for r in grp]),
          "step_last10": fmt([np.mean([x["distance_from_prev"]
                                       for x in r["iterations"][1:][-10:]])
                              for r in grp]),
          "faithfulness": fmt(faith),
          "failed_parses": sum(not x["parsed_ok"] for r in grp
                               for x in r["iterations"][1:]),
          "tokens_per_call": fmt([t for t in toks if t]),
          "latency_s": fmt([t for t in lat if t])})
  for name in ["cfr", "cfr_plus", "cfr_sim"]:
    log = base["exact"][name]
    i = log["iter"].index(iters)
    tab = base["tables"].get(f"{name}_current_T{iters}")
    rows.append({"game": game, "model": "-", "method": LABEL[name],
                 "budget": f"{iters} it", "n": 1,
                 "iterate": f"{log['current'][i] / u:.3f}",
                 "average": f"{log['average'][i] / u:.3f}",
                 "dominated_mass": f"{pt.dominated_mass(g, tab):.3f}" if tab else "",
                 "pure_rows": f"{pt.pure_row_share(tab):.3f}" if tab else ""})
  budget = base["matched_budget"]["hands"]
  for name in ["mccfr_outcome", "mccfr_external"]:
    s = base["sampled"][name]
    i = s["hands"].index(budget)
    rows.append({"game": game, "model": "-", "method": LABEL[name],
                 "budget": f"{budget} hands", "n": len(s["seeds"]),
                 "iterate": fmt([r[i] / u for r in s["current"]]),
                 "average": fmt([r[i] / u for r in s["average"]])})
  return rows


COLS = ["game", "model", "method", "budget", "n", "iterate", "average",
        "best_iterate", "dominated_mass", "pure_rows", "step_last10", "faithfulness",
        "failed_parses", "tokens_per_call", "latency_s"]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--models", nargs="*", default=None)
  ap.add_argument("--iters", type=int, default=25)
  args = ap.parse_args()
  runs = load_runs(args.models, args.iters)
  os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
  all_rows = []
  for bpath in sorted(glob.glob(os.path.join(ROOT, "data", "baselines", "*.json"))):
    with open(bpath) as f:
      base = json.load(f)
    game = base["game"]
    models = sorted({k[1] for k in runs if k[0] == game}) or ["no-LLM-runs-yet"]
    for model in models:
      tag = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{game}_{model_name(model)}")
      has_sampled = any((game, model, m, "sampled") in runs
                        for m in ["cai", "refine"])
      figs = [("exact", lambda: fig_exact(base, runs, game, model, args.iters))]
      if has_sampled or model == "no-LLM-runs-yet":
        figs.append(("sampled", lambda: fig_sampled(base, runs, game, model)))
      figs.append(("cycling", lambda: fig_cycling(runs, game, model, args.iters)))
      for kind, make in figs:
        fig = make()
        out = os.path.join(ROOT, "figures", f"{tag}_{kind}.png")
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print("wrote", os.path.relpath(out, ROOT))
      all_rows += summary_rows(base, runs, game, model, args.iters)

  with open(os.path.join(ROOT, "data", "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLS)
    w.writeheader()
    for r in all_rows:
      w.writerow({c: r.get(c, "") for c in COLS})
  lines = ["Normalized exploitability (uniform = 1, Nash = 0), mean ± sd over "
           "seeds. iterate = final current strategy; average = running "
           "reach-weighted average; step_last10 = mean change per update over "
           "the last 10 iterations; pure_rows = share of rows with max probability "
           ">= 0.95 in the final table.", "",
           "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
  for r in all_rows:
    lines.append("| " + " | ".join(str(r.get(c, "")) for c in COLS) + " |")
  with open(os.path.join(ROOT, "data", "summary.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
  print("wrote data/summary.md, data/summary.csv")
  print("\n".join(lines[2:]))


if __name__ == "__main__":
  main()
