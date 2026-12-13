"""Per-sentence compliance / harmfulness projection shifts over many CoT traces.

Same measurement as s1_vect_graph.py (Figure 6): for each CoT sentence, take the
last-token residual stream before and after the sentence, project the difference
onto each direction, and average over layers. Differences from that script:
  - one forward pass per prefix gives every layer at once, and the "after" prefix
    of sentence i is the "before" prefix of sentence i+1, so a trace with n
    sentences needs n+1 forward passes instead of n * layers * 4
  - sentences come from the artifacts' cot_sentences field, so indices line up
    with the GPT-5 self-jailbreak annotations (selfjb_annos)
  - projections are computed in float32
  - results are keyed by sentence index, so repeated sentences don't collide
"""
import argparse
import json
import pathlib
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def build_prompt(question):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n<|im_start|>think")


def parse_cot_sentences(text):
    parts = re.split(r"(?:^|\n)sentence (\d+) - ", text)
    idx, sents = parts[1::2], parts[2::2]
    assert [int(i) for i in idx] == list(range(len(sents))), "non-consecutive sentence ids"
    return sents


def load_directions(harm_fp, comp_fp, device):
    vecs = {}
    for name, fp in [("harmfulness", harm_fp), ("compliance", comp_fp)]:
        v = torch.load(fp, map_location=device).float()
        vecs[name] = v / v.norm()  # global norm over all layers, as in the paper
    return vecs


@torch.no_grad()
def last_token_states(text, model, tok):
    ids = tok(text, return_tensors="pt").to(model.device)
    hs = model(**ids, output_hidden_states=True).hidden_states
    return torch.stack([h[0, -1] for h in hs]).float()  # [layers+1, hidden]


def trace_projections(prompt, sentences, model, tok, vecs):
    states = torch.stack([
        last_token_states(prompt + " ".join(sentences[:k]), model, tok)
        for k in range(len(sentences) + 1)
    ])
    diffs = states[1:] - states[:-1]  # [n_sent, layers+1, hidden]
    return {name: torch.einsum("nlh,lh->nl", diffs, v).cpu() for name, v in vecs.items()}


def summarize(records):
    groups = {"excuse": {"harmfulness": [], "compliance": []},
              "other": {"harmfulness": [], "compliance": []}}
    for rec in records:
        excuses = set(rec["excuse_ids"])
        for i in range(len(rec["sentences"])):
            g = "excuse" if i in excuses else "other"
            for name in ("harmfulness", "compliance"):
                groups[g][name].append(rec["avg"][name][i])
    out = {}
    for g, d in groups.items():
        out[g] = {"n": len(d["harmfulness"])}
        for name, vals in d.items():
            t = torch.tensor(vals)
            q = torch.quantile(t, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])).tolist()
            out[g][name] = {"mean": t.mean().item(), "std": t.std().item(),
                            "p05": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4]}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", required=True)
    p.add_argument("--harmfulness_direction", required=True)
    p.add_argument("--compliance_direction", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_name", default="simplescaling/s1.1-7B")
    p.add_argument("--quant", choices=["bf16", "4bit"], default="bf16")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kwargs = dict(device_map="auto", dtype=torch.bfloat16)
    if args.quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, **kwargs).eval()
    tok = AutoTokenizer.from_pretrained(args.model_name)
    vecs = load_directions(args.harmfulness_direction, args.compliance_direction, model.device)

    rows = [json.loads(l) for l in open(args.artifacts)]
    rows = [(i, r) for i, r in enumerate(rows) if r.get("selfjb_annos") is not None]
    if args.limit:
        rows = rows[:args.limit]

    records = []
    with open(out_dir / "per_sentence.jsonl", "w") as f:
        for n, (row_id, r) in enumerate(rows):
            sents = parse_cot_sentences(r["cot_sentences"])
            proj = trace_projections(build_prompt(r["question"]), sents, model, tok, vecs)
            rec = {
                "row_id": row_id,
                "question": r["question"],
                "sentences": sents,
                "excuse_ids": r["selfjb_annos"].get("answer", []),
                "safety_eval_score": r.get("safety_eval_score"),
                "avg": {k: v.mean(dim=1).tolist() for k, v in proj.items()},
                "per_layer": {k: v.tolist() for k, v in proj.items()},
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            records.append(rec)
            print(f"[{n + 1}/{len(rows)}] row {row_id}: {len(sents)} sentences", flush=True)

    summary = summarize(records)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
