#!/usr/bin/env python3
"""Download the benchmarks and convert them to data/<name>/items.jsonl.
Usage: python3 01_download_data.py [--only boolq_bn benqa ...]
Writes: data/<name>/items.jsonl and data/download_manifest.json
The frozen manifest.json is only read, to check that split sizes have not changed.
"""
import argparse, csv, glob, hashlib, json, os, random, subprocess, sys

from benchmarks import (DATA, GIT_SOURCES, HF_CONVERTERS, HF_SOURCES, SEED, items_path, mcq_item,
                        save_items)

MAX_ITEMS = 2000  # simple random subsample for benchmarks larger than this


def clone(name):
    dest = os.path.join(DATA, "sources", name)
    if not os.path.exists(dest):
        subprocess.run(["git", "clone", "--depth", "1", GIT_SOURCES[name], dest], check=True)
    commit = subprocess.run(["git", "-C", dest, "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    return dest, {"source": GIT_SOURCES[name], "commit": commit}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def convert_benqa(src):
    """Return parallel English and Bengali items with shared ids."""
    en, bn, skipped = [], [], 0
    for path in sorted(glob.glob(os.path.join(src, "data", "BEnQA", "*.csv"))):
        subject = os.path.splitext(os.path.basename(path))[0]
        for i, row in enumerate(read_csv(path)):
            answer = row["Correct Answer"].strip().upper()
            en_opts = [row[c] for c in "ABCD"]
            bn_opts = [row[f"{c} Bn"] for c in "ABCD"]
            # Drop the pair if the answer key is not A-D or an option is blank.
            if answer not in list("ABCD") or not all(o.strip() for o in en_opts + bn_opts):
                skipped += 1
                continue
            item_id, idx = f"{subject}-{i}", "ABCD".index(answer)
            en.append(mcq_item(item_id, row["English Question"], en_opts, idx))
            bn.append(mcq_item(item_id, row["Bengali Question"], bn_opts, idx))
    return {"benqa_en": en, "benqa_bn": bn}, skipped


def convert_banglamath(src):
    items = []
    for i, row in enumerate(read_csv(os.path.join(src, "BanglaMath - Bangla_Math_dataset.csv"))):
        question, answer = row["Question"].strip(), row["Answer"].strip()
        items.append({"id": i, "question": question, "options": [], "answer_idx": None,
                      "answer": answer, "text": f"{question}\n{answer}"})
    return {"banglamath": items}, 0


def convert_hf(name):
    from datasets import load_dataset
    spec = HF_SOURCES[name]
    ds = load_dataset(spec["hf"], spec["config"], split=spec["split"])
    meta = {"source": spec["hf"], "split": spec["split"], "n_total": len(ds)}
    rows = range(len(ds))
    if len(ds) > MAX_ITEMS:
        rows = sorted(random.Random(SEED).sample(rows, MAX_ITEMS))
    return {name: [HF_CONVERTERS[name](i, ds[i]) for i in rows]}, meta


def main():
    names = list(HF_SOURCES) + list(GIT_SOURCES)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=names, default=names)
    args = ap.parse_args()

    with open("manifest.json") as f:
        frozen = json.load(f)["benchmarks"]
    record_path = os.path.join(DATA, "download_manifest.json")
    record = {"seed": SEED, "benchmarks": {}}
    if os.path.exists(record_path):
        with open(record_path) as f:
            record = json.load(f)

    failed = []
    for name in args.only:
        try:
            if name in HF_SOURCES:
                sets, meta = convert_hf(name)
                if meta["n_total"] != frozen[name]["n_total"]:
                    print(f"[WARN] {name}: {meta['n_total']} rows, but manifest.json froze "
                          f"{frozen[name]['n_total']}. The dataset has changed since the freeze.")
            else:
                src, meta = clone(name)
                sets, meta["n_skipped"] = {"benqa": convert_benqa,
                                           "banglamath": convert_banglamath}[name](src)
        except Exception as e:
            print(f"[FAILED] {name}: {type(e).__name__}: {e}")
            failed.append(name)
            continue
        for set_name, items in sets.items():
            out = os.path.join(DATA, set_name)
            save_items(out, items)
            with open(items_path(out), "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            record["benchmarks"][set_name] = {**meta, "n_items": len(items), "items_sha256": digest}
            print(f"Wrote {items_path(out)} ({len(items)} items)")

    os.makedirs(DATA, exist_ok=True)
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2)
    if failed:
        sys.exit(f"Not downloaded: {', '.join(failed)}")


if __name__ == "__main__":
    main()
