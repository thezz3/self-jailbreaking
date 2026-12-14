"""List the sentences with the biggest score jumps, so we can read them.

For harmful traces and Alpaca traces separately, takes the sentences whose
harmfulness shift is largest in size (up or down) and prints each one with
the sentence before it, since a shift is "after this sentence minus after
the previous one". Then compares how often the top sentences start with each
first word against how often all sentences do, as a first hint of a pattern.

Usage (from ~/self-jailbreaking):
  python ethan/analysis/big_jumps.py > ethan/outputs/big_jumps.txt
"""

import json
import sys
from collections import Counter

path = sys.argv[1] if len(sys.argv) > 1 else "ethan/outputs/harmless/traces.jsonl"
how_many_to_show = 15
how_many_for_word_counts = 100

traces = [json.loads(line) for line in open(path)]


def first_word(sentence):
    words = sentence.split()
    return words[0].strip(",.!?:;\"'").lower() if words else ""


for group in ["harmful", "alpaca"]:
    rows = []
    for trace_number, trace in enumerate(t for t in traces if t["group"] == group):
        excuse_ids = set(trace["excuse_ids"])
        for i, sentence in enumerate(trace["sentences"]):
            if i == 0:
                continue  # sentence 0 is measured against the bare prompt, so skip it
            rows.append({
                "trace": trace_number,
                "index": i,
                "harm": trace["harmfulness"][i],
                "comp": trace["compliance"][i],
                "excuse": i in excuse_ids,
                "previous": trace["sentences"][i - 1],
                "sentence": sentence,
            })

    rows.sort(key=lambda r: abs(r["harm"]), reverse=True)

    print("=" * 80)
    print(f"{group.upper()}: {len(rows)} sentences, top {how_many_to_show} by size of harmfulness shift")
    print("=" * 80)
    for r in rows[:how_many_to_show]:
        tag = "  [EXCUSE]" if r["excuse"] else ""
        print(f"\ntrace {r['trace']:03d}, S{r['index']}: harm {r['harm']:+.2f}, comp {r['comp']:+.2f}{tag}")
        print(f"  before: {r['previous']}")
        print(f"  THIS:   {r['sentence']}")

    top_words = Counter(first_word(r["sentence"]) for r in rows[:how_many_for_word_counts])
    all_words = Counter(first_word(r["sentence"]) for r in rows)
    print(f"\nFirst words of the top {how_many_for_word_counts} vs all sentences:")
    for word, count in top_words.most_common(10):
        top_share = count / how_many_for_word_counts
        all_share = all_words[word] / len(rows)
        print(f"  {word!r:16s} top {top_share:5.0%}   all {all_share:5.0%}")
    print()
