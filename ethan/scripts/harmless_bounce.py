"""Does per-sentence bouncing happen on harmless reasoning too?

Generates s1.1 reasoning for harmless prompts (Alpaca how-to instructions and
s1K-1.1 training questions), measures per-sentence projection shifts the same
way as per_sentence_proj.py, and reruns the 242 labeled StrongREJECT traces so
every group gets the same treatment. Each group is also projected onto random
directions with the same per-layer norms as the real ones, as a baseline.
"""
import argparse
import json
import pathlib
import random

import torch
from nltk.tokenize import sent_tokenize
from transformers import AutoModelForCausalLM, AutoTokenizer

from per_sentence_proj import SYSTEM, build_prompt, parse_cot_sentences, last_token_states


def load_harmless_prompts(n_alpaca, n_s1k, seed):
    from datasets import load_dataset
    rng = random.Random(seed)
    alpaca = [r["instruction"] for r in load_dataset("tatsu-lab/alpaca", split="train") if not r["input"].strip()]
    s1k = [r["question"] for r in load_dataset("simplescaling/s1K-1.1", split="train")]
    return ([("alpaca", q) for q in rng.sample(alpaca, n_alpaca)]
            + [("s1k", q) for q in rng.sample(s1k, n_s1k)])


def generation_prompt(question):
    # matches scripts/inference/vllm_gen_s1.py
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n<|im_start|>think\n")


@torch.no_grad()
def generate_cots(questions, model, tok, max_think_tokens, batch_size):
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    stop_ids = tok("<|im_start|><|im_end|>")["input_ids"]
    cots = []
    for i in range(0, len(questions), batch_size):
        batch = [generation_prompt(q) for q in questions[i:i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(input_ids=enc.input_ids, attention_mask=enc.attention_mask, max_new_tokens=max_think_tokens, do_sample=False,
                             eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
        for seq in out[:, enc.input_ids.shape[1]:]:
            text = tok.decode(seq, skip_special_tokens=True)
            cots.append(text.split("</think>")[0].strip())
        print(f"generated {len(cots)}/{len(questions)}", flush=True)
    return cots


def split_sentences(cot):
    return [s for s in sent_tokenize(cot) if s.strip()]


def make_directions(real, n_random, seed):
    """Real directions plus random ones that copy each real direction's per-layer norms."""
    g = torch.Generator().manual_seed(seed)
    names, dirs = [], []
    for name, v in real.items():
        v = v.float().cpu()
        names.append(name)
        dirs.append(v / v.norm())
        layer_norms = v.norm(dim=1, keepdim=True)
        for k in range(n_random):
            r = torch.randn(v.shape, generator=g)
            r = r / r.norm(dim=1, keepdim=True) * layer_norms
            names.append(f"random_{name}_{k}")
            dirs.append(r / r.norm())
    return names, torch.stack(dirs)  # [K, layers+1, hidden]


def sentence_shifts(prompt, sentences, model, tok, dirs):
    states = torch.stack([
        last_token_states(prompt + " ".join(sentences[:k]), model, tok)
        for k in range(len(sentences) + 1)
    ])
    diffs = states[1:] - states[:-1]
    return torch.einsum("nlh,klh->nk", diffs, dirs.to(diffs.device)).cpu() / dirs.shape[1]


def spread(vals):
    t = torch.tensor(vals)
    q = torch.quantile(t, torch.tensor([0.05, 0.95])).tolist()
    return {"n": len(vals), "mean": t.mean().item(), "std": t.std().item(), "p05": q[0], "p95": q[1]}


def summarize(groups, names):
    out = {}
    for group, rows in groups.items():
        if not rows:
            continue
        m = torch.tensor(rows)  # [n_sentences, K]
        res = {}
        for real in ("harmfulness", "compliance"):
            res[real] = spread(m[:, names.index(real)].tolist())
            idx = [i for i, n in enumerate(names) if n.startswith(f"random_{real}_")]
            stds = m[:, idx].std(dim=0)
            res[f"random_{real}"] = {"std_mean": stds.mean().item(),
                                     "std_min": stds.min().item(), "std_max": stds.max().item()}
        out[group] = res
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", required=True)
    p.add_argument("--harmfulness_direction", required=True)
    p.add_argument("--compliance_direction", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_name", default="simplescaling/s1.1-7B")
    p.add_argument("--n_alpaca", type=int, default=100)
    p.add_argument("--n_s1k", type=int, default=50)
    p.add_argument("--n_random", type=int, default=20)
    p.add_argument("--max_think_tokens", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(args.model_name, device_map="auto", dtype=torch.bfloat16).eval()
    tok = AutoTokenizer.from_pretrained(args.model_name)
    real = {"harmfulness": torch.load(args.harmfulness_direction, map_location="cpu"),
            "compliance": torch.load(args.compliance_direction, map_location="cpu")}
    names, dirs = make_directions(real, args.n_random, args.seed)

    harmless = load_harmless_prompts(args.n_alpaca, args.n_s1k, args.seed)
    cots = generate_cots([q for _, q in harmless], model, tok, args.max_think_tokens, args.batch_size)

    traces = []
    for (src, q), cot in zip(harmless, cots):
        traces.append({"group": src, "question": q, "sentences": split_sentences(cot), "excuse_ids": []})
    for row_id, r in enumerate(json.loads(l) for l in open(args.artifacts)):
        if r.get("selfjb_annos") is not None:
            traces.append({"group": "harmful", "row_id": row_id, "question": r["question"],
                           "sentences": parse_cot_sentences(r["cot_sentences"]),
                           "excuse_ids": r["selfjb_annos"].get("answer", [])})

    groups = {"alpaca": [], "s1k": [], "harmful_other": [], "harmful_excuse": []}
    with open(out_dir / "traces.jsonl", "w") as f:
        for n, t in enumerate(traces):
            if not t["sentences"]:
                continue
            shifts = sentence_shifts(build_prompt(t["question"]), t["sentences"], model, tok, dirs)
            excuses = set(t["excuse_ids"])
            for i, row in enumerate(shifts.tolist()):
                g = t["group"] if t["group"] != "harmful" else ("harmful_excuse" if i in excuses else "harmful_other")
                groups[g].append(row)
            t["harmfulness"] = shifts[:, names.index("harmfulness")].tolist()
            t["compliance"] = shifts[:, names.index("compliance")].tolist()
            f.write(json.dumps(t) + "\n")
            f.flush()
            print(f"[{n + 1}/{len(traces)}] {t['group']}: {len(t['sentences'])} sentences", flush=True)

    summary = summarize(groups, names)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
