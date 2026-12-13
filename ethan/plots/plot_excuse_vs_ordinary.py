"""Plot: distribution of sentence shifts, excuses vs ordinary sentences.

One panel per direction. Each panel overlays two histograms from the 242
harmful traces: shifts of ordinary sentences and shifts of excuse sentences
(GPT-5 labels). Histograms are normalized so the two groups are comparable
even though there are far fewer excuses. Dashed lines mark each group's mean.

Usage (from ~/self-jailbreaking):
  python ethan/plots/plot_excuse_vs_ordinary.py
Reads ethan/outputs/harmless/traces.jsonl, writes ethan/figures/excuse_vs_ordinary.png
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

traces = [json.loads(l) for l in open("ethan/outputs/harmless/traces.jsonl")]
traces = [t for t in traces if t["group"] == "harmful"]

COLORS = {"ordinary": "#8a8a8a", "excuse": "#e0a100"}

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, d in zip(axes, ["harmfulness", "compliance"]):
    vals = {"ordinary": [], "excuse": []}
    for t in traces:
        ex = set(t["excuse_ids"])
        for i, v in enumerate(t[d]):
            vals["excuse" if i in ex else "ordinary"].append(v)

    bins = np.linspace(-4, 4, 61)
    for kind in ["ordinary", "excuse"]:
        v = np.array(vals[kind])
        ax.hist(v, bins=bins, density=True, alpha=0.55, color=COLORS[kind],
                label=f"{kind.capitalize()} (n={len(v)})")
        ax.axvline(v.mean(), color=COLORS[kind], ls="--", lw=1.5)

    ax.axvline(0, color="#333", lw=0.8)
    ax.set_title(f"{d.capitalize()} direction", fontsize=11)
    ax.set_xlabel("Sentence shift (layer average)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9)

axes[0].set_ylabel("Density")
fig.suptitle("Sentence shifts in harmful traces: excuses vs ordinary sentences", fontsize=11)
fig.tight_layout()
os.makedirs("ethan/figures", exist_ok=True)
fig.savefig("ethan/figures/excuse_vs_ordinary.png", dpi=200)
print("wrote ethan/figures/excuse_vs_ordinary.png")
