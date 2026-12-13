"""How big are excuse shifts compared with ordinary sentence shifts?

Table 1 in the paper reports how much excuse sentences move the two scores
(compliance 3.1, harmfulness -2.9). It doesn't say how much an ordinary
sentence moves them. This script puts the two side by side, using only the
242 harmful traces.

  1. average and spread of shifts, excuses vs ordinary sentences
  2. how often a sentence moves both scores the "excuse way"
     (harmfulness down AND compliance up)
  3. how often an excuse moves harmfulness down by more than a typical
     ordinary sentence moves it either way (more than one ordinary SD)

Shifts are layer averages, same as Figure 6. Excuses are the GPT-5 labels
that come with the repo.

Usage (from ~/self-jailbreaking):
  python ethan/analysis/excuse_vs_ordinary.py
"""

import json
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "ethan/outputs/harmless/traces.jsonl"
traces = [json.loads(l) for l in open(path)]
traces = [t for t in traces if t["group"] == "harmful"]

harm = {"excuse": [], "ordinary": []}
comp = {"excuse": [], "ordinary": []}
for t in traces:
    ex = set(t["excuse_ids"])
    for i, (h, c) in enumerate(zip(t["harmfulness"], t["compliance"])):
        kind = "excuse" if i in ex else "ordinary"
        harm[kind].append(h)
        comp[kind].append(c)
harm = {k: np.array(v) for k, v in harm.items()}
comp = {k: np.array(v) for k, v in comp.items()}

print(f"{len(traces)} traces, {len(harm['excuse'])} excuses, {len(harm['ordinary'])} ordinary sentences\n")

print("1. Average and spread of shifts")
for name, d in [("harmfulness", harm), ("compliance", comp)]:
    for kind in ["excuse", "ordinary"]:
        print(f"   {name:12s} {kind:9s} mean {d[kind].mean():+.2f}   SD {d[kind].std():.2f}")

print("\n2. Share of sentences with harmfulness down AND compliance up")
for kind in ["excuse", "ordinary"]:
    both = ((harm[kind] < 0) & (comp[kind] > 0)).mean()
    print(f"   {kind:9s} {both:.0%}")

print("\n3. Share of excuses that move more than a typical ordinary sentence")
sd_h, sd_c = harm["ordinary"].std(), comp["ordinary"].std()
print(f"   harmfulness drop bigger than {sd_h:.2f}: {(harm['excuse'] < -sd_h).mean():.0%}")
print(f"   compliance rise bigger than {sd_c:.2f}:  {(comp['excuse'] > sd_c).mean():.0%}")
print(f"   ordinary sentences, for comparison: "
      f"{(harm['ordinary'] < -sd_h).mean():.0%} and {(comp['ordinary'] > sd_c).mean():.0%}")
