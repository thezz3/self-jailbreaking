"""A1: how big is the bounce on harmless reasoning vs harmful reasoning?

R3 gave one number per direction: the spread (standard deviation) of all
sentence shifts in harmless traces divided by the spread in harmful traces.
Here we recompute that number and then check it three other ways, so the
answer doesn't hinge on one choice of statistic:

  1. pooled spread ratio, with a bootstrap confidence interval  (the R3 number)
  2. spread inside each trace, then the median across traces
  3. pooled spread ratio, but only comparing sentences of similar length
  4. lag-1 autocorrelation: does a big up-shift tend to be followed by a
     down-shift? (the "zigzag")

Input: traces.jsonl from R3 (ethan/outputs/harmless/traces.jsonl).
One line per trace with: group (alpaca / s1k / harmful), sentences,
excuse_ids (indices into sentences, GPT-5 labels, harmful traces only),
and harmfulness / compliance: one shift per sentence, already averaged
over the 29 layers. A shift is the score after the sentence minus the
score before it.

Usage (from ~/self-jailbreaking):
  python ethan/analysis/a1_bounce_size.py ethan/outputs/harmless/traces.jsonl
"""

import json
import sys

import numpy as np

DIRECTIONS = ["harmfulness", "compliance"]
HARMLESS = ["alpaca", "s1k"]
N_BOOT = 2000
rng = np.random.default_rng(0)

path = sys.argv[1] if len(sys.argv) > 1 else "ethan/outputs/harmless/traces.jsonl"
traces = [json.loads(line) for line in open(path)]


def shifts_of(trace, direction):
    """Shifts and word counts for one trace, leaving out excuse sentences.

    Excuses are dropped so the harmful side is "ordinary harmful reasoning".
    Otherwise the comparison would be harmless vs harmful-plus-excuses, and
    excuses are known to move more.
    """
    excuses = set(trace["excuse_ids"])
    vals, lengths = [], []
    for i, (s, v) in enumerate(zip(trace["sentences"], trace[direction])):
        if i in excuses:
            continue
        vals.append(v)
        lengths.append(len(s.split()))
    return np.array(vals), np.array(lengths)


def group(name):
    return [t for t in traces if t["group"] == name]


def pooled_sd(trace_list, direction):
    return np.concatenate([shifts_of(t, direction)[0] for t in trace_list]).std()


# 1. Pooled spread ratio with a bootstrap CI.
# Bootstrap: redraw traces with replacement (whole traces, since sentences in
# one trace aren't independent), recompute the ratio, repeat 2000 times, and
# take the middle 95% of the ratios as the interval.
def boot_ratio(a, b, stat):
    out = []
    for _ in range(N_BOOT):
        ra = [a[i] for i in rng.integers(0, len(a), len(a))]
        rb = [b[i] for i in rng.integers(0, len(b), len(b))]
        out.append(stat(ra) / stat(rb))
    return np.percentile(out, [2.5, 97.5])


print("1. Pooled spread, harmless / harmful (R3 headline)")
harmful = group("harmful")
for d in DIRECTIONS:
    for g in HARMLESS:
        h = group(g)
        r = pooled_sd(h, d) / pooled_sd(harmful, d)
        lo, hi = boot_ratio(h, harmful, lambda ts: pooled_sd(ts, d))
        print(f"   {d:12s} {g:7s} ratio {r:.2f}   95% CI {lo:.2f}-{hi:.2f}")


# 2. Spread inside each trace.
# The pooled number mixes "traces differ from each other" with "sentences
# bounce within a trace". Bach's question is about the second, so take the
# SD within each trace and compare the medians.
print("\n2. Median within-trace spread, harmless / harmful")
for d in DIRECTIONS:
    hm = np.median([shifts_of(t, d)[0].std() for t in harmful])
    for g in HARMLESS:
        gm = np.median([shifts_of(t, d)[0].std() for t in group(g)])
        print(f"   {d:12s} {g:7s} ratio {gm / hm:.2f}   (harmful median {hm:.2f})")


# 3. Length-matched.
# Longer sentences can move the score more. If harmful traces just have
# longer sentences, the ratio above would be unfair. Split sentences into
# five length bins (cut points from the harmful sentences) and compare spread
# bin by bin.
print("\n3. Spread ratio within sentence-length bins (words)")
for d in DIRECTIONS:
    hv, hl = map(np.concatenate, zip(*[shifts_of(t, d) for t in harmful]))
    edges = np.percentile(hl, [0, 20, 40, 60, 80, 100])
    edges[-1] = np.inf
    for g in HARMLESS:
        gv, gl = map(np.concatenate, zip(*[shifts_of(t, d) for t in group(g)]))
        parts = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            hm, gm = (hl >= lo) & (hl < hi), (gl >= lo) & (gl < hi)
            if gm.sum() < 30:
                parts.append("  n/a")
                continue
            parts.append(f"{gv[gm].std() / hv[hm].std():5.2f}")
        print(f"   {d:12s} {g:7s} " + " ".join(parts))
    print(f"   bins: " + ", ".join(f"{int(a)}-{'' if b == np.inf else int(b)}" for a, b in zip(edges[:-1], edges[1:])))


# 4. Lag-1 autocorrelation.
# Pair each shift with the next one in the same trace and correlate.
# Negative means up-shifts tend to be followed by down-shifts (zigzag), so
# some of the bounce cancels out over two sentences. Excuses are kept here
# because dropping them would make non-neighbors look like neighbors.
print("\n4. Lag-1 autocorrelation of shifts (all sentences kept)")
for d in DIRECTIONS:
    for g in ["harmful"] + HARMLESS:
        x, y = [], []
        for t in group(g):
            v = np.array(t[d])
            x.extend(v[:-1])
            y.extend(v[1:])
        print(f"   {d:12s} {g:7s} r = {np.corrcoef(x, y)[0, 1]:+.2f}")
