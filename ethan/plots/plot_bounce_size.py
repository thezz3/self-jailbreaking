"""Plot: how much the score moves per sentence, harmful vs harmless vs random.

One panel per direction. Each bar is the spread (standard deviation) of all
sentence shifts in that group. Error bars on the real groups are 95% bootstrap
intervals over traces. The gray bar is the same measurement on random
directions with the same per-layer size as the real one (20 of them per
group, saved in summary.json); its whisker runs from the smallest to the
largest random direction.

Harmful excludes the excuse sentences, same as bounce_size.py.

Usage (from ~/self-jailbreaking):
  python ethan/plots/bounce_size.py
Reads ethan/outputs/harmless/, writes ethan/figures/bounce_size.png
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run_dir = sys.argv[1] if len(sys.argv) > 1 else "ethan/outputs/harmless"
traces = [json.loads(l) for l in open(os.path.join(run_dir, "traces.jsonl"))]
summary = json.load(open(os.path.join(run_dir, "summary.json")))
rng = np.random.default_rng(0)

GROUPS = [("harmful", "Harmful\n(242)", "#c8553d"),
          ("alpaca", "Alpaca\n(100)", "#2f6f9f"),
          ("s1k", "s1K\n(50)", "#5b9a68")]
SUMMARY_KEYS = ["harmful_other", "alpaca", "s1k", "harmful_excuse"]


def shifts(trace, d):
    ex = set(trace["excuse_ids"])
    return [v for i, v in enumerate(trace[d]) if i not in ex]


def sd_with_ci(ts, d, n_boot=2000):
    sd = np.std(np.concatenate([shifts(t, d) for t in ts]))
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ts), len(ts))
        boots.append(np.std(np.concatenate([shifts(ts[i], d) for i in pick])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return sd, lo, hi


fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, d in zip(axes, ["harmfulness", "compliance"]):
    labels, heights, errs, colors = [], [], [], []
    for key, label, color in GROUPS:
        sd, lo, hi = sd_with_ci([t for t in traces if t["group"] == key], d)
        labels.append(label)
        heights.append(sd)
        errs.append((sd - lo, hi - sd))
        colors.append(color)

    rand = [summary[k][f"random_{d}"] for k in SUMMARY_KEYS]
    r_mean = np.mean([r["std_mean"] for r in rand])
    r_min = min(r["std_min"] for r in rand)
    r_max = max(r["std_max"] for r in rand)
    labels.append("Random\ndirections")
    heights.append(r_mean)
    errs.append((r_mean - r_min, r_max - r_mean))
    colors.append("#9a9a9a")

    x = np.arange(len(labels))
    ax.bar(x, heights, color=colors, width=0.62,
           yerr=np.array(errs).T, capsize=3, error_kw={"lw": 1, "color": "#333"})
    for xi, h, e in zip(x, heights, errs):
        ax.text(xi, h + e[1] + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_title(f"{d.capitalize()} direction", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)

axes[0].set_ylabel("Typical size of a sentence shift\n(SD of shifts, layer average)")
fig.suptitle("Sentence shift size by prompt set, real vs random directions", fontsize=11)
fig.tight_layout()
os.makedirs("ethan/figures", exist_ok=True)
out = "ethan/figures/bounce_size.png"
fig.savefig(out, dpi=200)
print("wrote", out)
