#!/usr/bin/env python3
"""Min-K% Prob contamination signal (Shi et al., ICLR 2024) for open-weight models.
Usage: python3 02_min_k_prob.py --model Qwen/Qwen2.5-1.5B-Instruct --bench data/boolq_bn
Writes: outputs/<model>/<bench>/mink.csv  (one row per item)

For the AUROC in 06_analyze.py, run it again on a private probe set saved as data/probe/items.jsonl.
"""
import argparse, csv, os
import torch

from benchmarks import load_items, load_model, output_dir


def min_k_score(model, tok, text, k_pcts):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(model.device)
    with torch.no_grad():
        logits = model(ids).logits
    logprobs = torch.log_softmax(logits[0, :-1].float(), dim=-1)
    token_lp = logprobs.gather(1, ids[0, 1:].unsqueeze(1)).squeeze(1).sort().values
    return {f"mink_{k}": token_lp[:max(1, int(len(token_lp) * k / 100))].mean().item() for k in k_pcts}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", required=True, help="folder holding items.jsonl, e.g. data/boolq_bn")
    ap.add_argument("--k", nargs="+", type=int, default=[10, 20])
    ap.add_argument("--limit", type=int, help="score only the first N items")
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args()

    items = load_items(args.bench)[:args.limit]
    tok, model = load_model(args.model, args.load_4bit)
    path = os.path.join(output_dir(args.model, args.bench), "mink.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id"] + [f"mink_{k}" for k in args.k])
        writer.writeheader()
        for it in items:
            writer.writerow({"id": it["id"], **min_k_score(model, tok, it["text"], args.k)})
    print(f"Wrote {path} ({len(items)} items)")
