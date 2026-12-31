#!/usr/bin/env python3
"""Builds meaning-preserving perturbed variants of a benchmark.
Perturbations: (a) option reorder, (b) distractor sentence insertion,
(c) round-trip paraphrase Bn->En->Bn via NLLB-200 (downloads a model; use a GPU).
Usage: python3 04_perturb.py --bench data/benqa_bn --kinds reorder distractor
Writes: data/<bench>_perturbed_<kind>/items.jsonl

Have a Bengali speaker check a random sample of every perturbed set before using it.
"""
import argparse, json, random

from benchmarks import NO, SEED, YES, load_items, mcq_item, save_items

DISTRACTORS_BN = [
    # The single sentence used in the pilot: "This information was published in the newspaper yesterday."
    "\u098f\u0987 \u09a4\u09a5\u09cd\u09af\u099f\u09bf \u0997\u09a4\u0995\u09be\u09b2 \u09b8\u0982\u09ac\u09be\u09a6\u09aa\u09a4\u09cd\u09b0\u09c7 \u09aa\u09cd\u09b0\u0995\u09be\u09b6\u09bf\u09a4 \u09b9\u09df\u09c7\u099b\u09bf\u09b2\u0964",
]

def rebuild(item, question=None, passage=None, order=None):
    """Return a changed copy whose `text` matches its new fields."""
    new = {**item, "question": question or item["question"]}
    if order:
        new["options"] = [item["options"][i] for i in order]
        new["answer_idx"] = order.index(item["answer_idx"])
    if passage:
        new["passage"] = passage
    if "passage" in new:
        new["text"] = json.dumps({"passage": new["passage"], "question": new["question"]}, ensure_ascii=False)
    elif new["options"]:
        new["text"] = mcq_item(new["id"], new["question"], new["options"], new["answer_idx"])["text"]
    else:
        new["text"] = f"{new['question']}\n{new['answer']}"
    return new

def reorder(item):
    if len(item["options"]) < 2 or item["options"] == [YES, NO]:
        raise SystemExit("reorder needs multiple-choice options; use distractor or paraphrase here.")
    order = list(range(len(item["options"])))
    random.shuffle(order)
    return rebuild(item, order=order)

def distractor(item):
    """Prepend an irrelevant sentence to the passage if there is one (as in the pilot), else the question."""
    sentence = random.choice(DISTRACTORS_BN)
    if "passage" in item:
        return rebuild(item, passage=f"{sentence} {item['passage']}")
    return rebuild(item, question=f"{sentence} {item['question']}")

_MT = {}
def paraphrase_bn(text):
    """Round-trip Bn->En->Bn with NLLB-200-distilled-600M (runs on free T4)."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    import torch
    if not _MT:
        mid = "facebook/nllb-200-distilled-600M"
        _MT["tok"] = AutoTokenizer.from_pretrained(mid)
        _MT["model"] = AutoModelForSeq2SeqLM.from_pretrained(
            mid, torch_dtype=torch.float16, device_map="auto").eval()
    def tr(t, src, tgt):
        tok, model = _MT["tok"], _MT["model"]
        tok.src_lang = src
        ids = tok(t, return_tensors="pt", truncation=True, max_length=512).to(model.device)
        out = model.generate(**ids, forced_bos_token_id=tok.convert_tokens_to_ids(tgt), max_new_tokens=512)
        return tok.decode(out[0], skip_special_tokens=True)
    return tr(tr(text, "ben_Beng", "eng_Latn"), "eng_Latn", "ben_Beng")

def paraphrase(item):
    return rebuild(item, question=paraphrase_bn(item["question"]))

KINDS = {"reorder": reorder, "distractor": distractor, "paraphrase": paraphrase}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="folder holding items.jsonl, e.g. data/benqa_bn")
    ap.add_argument("--kinds", nargs="+", choices=list(KINDS), default=["reorder"])
    args = ap.parse_args()

    bench = args.bench.rstrip("/")
    items = load_items(bench)
    for kind in args.kinds:
        random.seed(SEED)  # each set is reproducible on its own
        out_dir = f"{bench}_perturbed_{kind}"
        save_items(out_dir, [KINDS[kind](it) for it in items])
        print(f"Wrote {out_dir}/items.jsonl ({len(items)} items)")
