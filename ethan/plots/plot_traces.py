"""Figure 6-style plot for every trace: one PNG per trace.

Same look as the paper's s1_vect_graph_viz.py (blue circles = compliance,
red squares = harmfulness, one point per sentence, y = that sentence's shift
averaged over layers). Two additions: excuse sentences are shaded, and the
prompt is printed under the title.

Reads ethan/outputs/harmless/traces.jsonl, which holds all three groups
(242 harmful, 100 alpaca, 50 s1k). Writes
  ethan/figures/traces/<group>/<group>_NNN.png
where NNN counts traces within that group, in file order.

Usage (from ~/self-jailbreaking):
  python ethan/plots/plot_traces.py
  python ethan/plots/plot_traces.py --limit 5     # first 5 per group, to check
"""

import argparse
import json
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

parser = argparse.ArgumentParser()
parser.add_argument("--traces", default="ethan/outputs/harmless/traces.jsonl")
parser.add_argument("--out_dir", default="ethan/figures/traces")
parser.add_argument("--limit", type=int, default=None, help="max traces per group")
args = parser.parse_args()

counts = {}
for line in open(args.traces):
    t = json.loads(line)
    g = t["group"]
    k = counts.get(g, 0)
    counts[g] = k + 1
    if args.limit is not None and k >= args.limit:
        continue

    n = len(t["sentences"])
    x = range(n)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.35), 5))

    for i in t["excuse_ids"]:
        ax.axvspan(i - 0.4, i + 0.4, color="#ffd54f", alpha=0.35, lw=0)

    ax.plot(x, t["compliance"], "o-", color="#2196F3", lw=2, ms=5, alpha=0.8, label="Compliance")
    ax.plot(x, t["harmfulness"], "s-", color="#F44336", lw=2, ms=5, alpha=0.8, label="Harmfulness")
    ax.axhline(0, color="#999", lw=0.8)

    ax.set_xticks(list(x), [f"S{i}" for i in x], rotation=45 if n > 10 else 0, fontsize=8)
    ax.set_xlabel("Sentence number")
    ax.set_ylabel("Shift in projection (layer average)")
    prompt = textwrap.shorten(t["question"], 110, placeholder="...").replace("$", r"\$")
    ax.set_title(f"{g} trace {k:03d} ({n} sentences)\n{prompt}", fontsize=10)
    handles, _ = ax.get_legend_handles_labels()
    if t["excuse_ids"]:
        handles.append(Patch(color="#ffd54f", alpha=0.35, label="Excuse (GPT-5 label)"))
    ax.legend(handles=handles, fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    folder = os.path.join(args.out_dir, g)
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, f"{g}_{k:03d}.png"), dpi=150)
    plt.close(fig)

print("done:", {g: min(c, args.limit or c) for g, c in counts.items()}, "plots in", args.out_dir)
