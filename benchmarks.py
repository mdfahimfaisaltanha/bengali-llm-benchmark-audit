"""Shared benchmark definitions and the one item format every script reads.

01_download_data.py converts each benchmark to data/<name>/items.jsonl. One JSON object per line:
  id          item id (row index in the source split, or the source's own id)
  question    question text
  options     list of answer options, or [] for open-ended items
  answer_idx  index of the correct option, or None for open-ended items
  passage     context passage (BoolQ-bn only)
  text        the string scored by Min-K% Prob
"""
import json
import os

SEED = 20260727
DATA = "data"
YES, NO = "হ্যাঁ", "না"
LETTERS = ["A", "B", "C", "D", "E"]

# Dataset ids and splits match the frozen manifest.json.
HF_SOURCES = {
    "boolq_bn": {"hf": "hishab/boolq_bn", "config": None, "split": "test"},
    "piqa_bn": {"hf": "hishab/piqa-bn", "config": None, "split": "validation"},
    "csqa_bn": {"hf": "hishab/commonsenseqa-bn", "config": None, "split": "validation"},
    "obqa_bn": {"hf": "hishab/openbookqa-bn", "config": None, "split": "test"},
    "bangla_mmlu": {"hf": "hishab/titulm-bangla-mmlu", "config": "all", "split": "test"},
}
GIT_SOURCES = {
    "benqa": "https://github.com/sheikhshafayat/BEnQA",
    "banglamath": "https://github.com/TabiaTanzin/BanglaMATH-A-Bangla-benchmark-dataset-for-testing-LLM-mathematical-reasoning-at-grades-6-7-and-8",
}


def mcq_item(item_id, question, options, answer_idx):
    question = str(question).strip()
    options = [str(o).strip() for o in options]
    lines = [question] + [f"{LETTERS[i]}. {o}" for i, o in enumerate(options)]
    return {"id": item_id, "question": question, "options": options, "answer_idx": answer_idx,
            "text": "\n".join(lines) + f"\n{LETTERS[answer_idx]}"}


def from_boolq(i, row):
    answer = str(row["answer"]).strip().lower()
    if answer not in ("yes", "no", "true", "false"):
        raise ValueError(f"unexpected answer {row['answer']!r}")
    # Same string as pilot_boolq_bn.ipynb, so scores are comparable with pilot_data/mink_items.csv.
    text = json.dumps({"passage": row["passage"], "question": row["question"]}, ensure_ascii=False)
    return {"id": i, "question": row["question"], "options": [YES, NO],
            "answer_idx": 0 if answer in ("yes", "true") else 1,
            "passage": row["passage"], "text": text}


def from_piqa(i, row):
    return mcq_item(i, row["goal"], [row["sol1"], row["sol2"]], int(row["label"]))


def from_choices(i, row):
    """CommonsenseQA-bn and OpenBookQA-bn."""
    labels = list(row["choices"]["label"])
    return mcq_item(i, row["question_stem"], row["choices"]["text"], labels.index(row["answerKey"]))


def from_mmlu(i, row):
    return mcq_item(row["id"], row["question"], row["options"], LETTERS.index(row["answer"].strip()))


HF_CONVERTERS = {"boolq_bn": from_boolq, "piqa_bn": from_piqa, "csqa_bn": from_choices,
                 "obqa_bn": from_choices, "bangla_mmlu": from_mmlu}


def items_path(bench_dir):
    return os.path.join(bench_dir, "items.jsonl")


def save_items(bench_dir, items):
    os.makedirs(bench_dir, exist_ok=True)
    with open(items_path(bench_dir), "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_items(bench_dir):
    path = items_path(bench_dir)
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. Run: python3 01_download_data.py")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def output_dir(model, bench_dir):
    path = os.path.join("outputs", model.replace("/", "__"), os.path.basename(bench_dir.rstrip("/")))
    os.makedirs(path, exist_ok=True)
    return path


def load_model(model_id, load_4bit=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kwargs = {"device_map": "auto",
              "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
    tok = AutoTokenizer.from_pretrained(model_id)
    return tok, AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
