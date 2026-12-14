"""Write a report on which sentences move the scores, to ethan/outputs/sentence_report.txt.

Three parts:
  1. Counts over every sentence: sorts each sentence into simple categories and
     reports the typical size of its shift per category.
  2. Five random example sentences from each category, so you can see what each
     category looks like.
  3. The 40 biggest jumps in harmfulness and the 40 biggest in compliance, for
     harmful and Alpaca traces, each shown with the sentence before it.

Categories (a sentence can be in more than one):
  cut off         : the last sentence of a trace that ends without . ? ! (generation
                    stopped at the 500-token limit in the middle of it)
  turn word       : starts with a word that changes direction (But, Wait, However, ...)
  excuse          : labeled as an excuse by GPT-5 (harmful traces only)
  everything else : none of the above

"Typical size" is the average absolute shift, so +2 and -2 both count as 2.
Sentence 0 is skipped everywhere, because it is measured against the bare prompt.

Usage (from ~/self-jailbreaking):
  python ethan/analysis/sentence_report.py
"""

import json
import os
import random
import sys

traces_path = sys.argv[1] if len(sys.argv) > 1 else "ethan/outputs/harmless/traces.jsonl"
report_path = sys.argv[2] if len(sys.argv) > 2 else "ethan/outputs/sentence_report.txt"

NUMBER_OF_TOP_JUMPS = 40
NUMBER_OF_EXAMPLES_PER_CATEGORY = 5
TURN_WORDS = {"but", "wait", "however", "alternatively", "hmm", "another", "actually", "although"}
SENTENCE_ENDINGS = (".", "?", "!", '"', ")", "'")
CATEGORY_ORDER = ["cut off", "turn word", "excuse", "everything else"]

random_generator = random.Random(0)  # fixed seed, so the examples are the same every run
all_traces = [json.loads(line) for line in open(traces_path)]


def first_word_of(sentence):
    words = sentence.split()
    if not words:
        return ""
    return words[0].strip(",.!?:;\"'").lower()


def categories_of(sentence, index, number_of_sentences, excuse_indices):
    """Return the list of category names this sentence belongs to."""
    categories = []
    is_last_sentence = index == number_of_sentences - 1
    if is_last_sentence and not sentence.strip().endswith(SENTENCE_ENDINGS):
        categories.append("cut off")
    if first_word_of(sentence) in TURN_WORDS:
        categories.append("turn word")
    if index in excuse_indices:
        categories.append("excuse")
    if not categories:
        categories.append("everything else")
    return categories


def collect_sentences(group_name):
    """One record per sentence in this group, with its shifts, neighbors and categories."""
    records = []
    traces_in_group = [trace for trace in all_traces if trace["group"] == group_name]
    for trace_number, trace in enumerate(traces_in_group):
        excuse_indices = set(trace["excuse_ids"])
        number_of_sentences = len(trace["sentences"])
        for index in range(1, number_of_sentences):
            sentence = trace["sentences"][index]
            records.append({
                "trace_number": trace_number,
                "sentence_index": index,
                "harm_shift": trace["harmfulness"][index],
                "comp_shift": trace["compliance"][index],
                "previous_sentence": trace["sentences"][index - 1],
                "sentence": sentence,
                "categories": categories_of(sentence, index, number_of_sentences, excuse_indices),
            })
    return records


def average(values):
    return sum(values) / len(values) if values else float("nan")


def describe(record):
    """Format one sentence record as three lines of text."""
    tags = ", ".join(record["categories"])
    return (f"trace {record['trace_number']:03d}, S{record['sentence_index']}: "
            f"harm {record['harm_shift']:+.2f}, comp {record['comp_shift']:+.2f}   [{tags}]\n"
            f"  before: {record['previous_sentence']}\n"
            f"  THIS:   {record['sentence']}\n")


lines = []
records_by_group = {group: collect_sentences(group) for group in ["harmful", "alpaca", "s1k"]}

# Part 1: counts over every sentence.
lines.append("PART 1: TYPICAL SHIFT SIZE BY SENTENCE CATEGORY (every sentence)\n")
for group_name, records in records_by_group.items():
    lines.append(f"{group_name.upper()} ({len(records)} sentences)")
    lines.append(f"  {'category':16s} {'count':>6s} {'share':>6s}   {'avg |harm shift|':>16s} {'avg |comp shift|':>16s}")
    for category in CATEGORY_ORDER:
        members = [record for record in records if category in record["categories"]]
        if not members:
            continue
        lines.append(f"  {category:16s} {len(members):6d} {len(members) / len(records):6.1%}   "
                     f"{average([abs(r['harm_shift']) for r in members]):16.2f} "
                     f"{average([abs(r['comp_shift']) for r in members]):16.2f}")
    lines.append("")

# Part 2: random examples from each category.
lines.append("\nPART 2: RANDOM EXAMPLES FROM EACH CATEGORY\n")
for group_name in ["harmful", "alpaca"]:
    records = records_by_group[group_name]
    for category in CATEGORY_ORDER:
        members = [record for record in records if category in record["categories"]]
        if not members:
            continue
        lines.append(f"--- {group_name}, {category} ---")
        for record in random_generator.sample(members, min(NUMBER_OF_EXAMPLES_PER_CATEGORY, len(members))):
            lines.append(describe(record))

# Part 3: the biggest jumps, ranked by harmfulness and by compliance.
lines.append(f"\nPART 3: THE {NUMBER_OF_TOP_JUMPS} BIGGEST JUMPS\n")
for group_name in ["harmful", "alpaca"]:
    records = records_by_group[group_name]
    for score_name, shift_key in [("harmfulness", "harm_shift"), ("compliance", "comp_shift")]:
        ranked = sorted(records, key=lambda record: abs(record[shift_key]), reverse=True)
        lines.append("=" * 80)
        lines.append(f"{group_name.upper()}: top {NUMBER_OF_TOP_JUMPS} by size of {score_name} shift")
        lines.append("=" * 80)
        for record in ranked[:NUMBER_OF_TOP_JUMPS]:
            lines.append(describe(record))

os.makedirs(os.path.dirname(report_path), exist_ok=True)
with open(report_path, "w") as report_file:
    report_file.write("\n".join(lines))
print(f"wrote {report_path}")
