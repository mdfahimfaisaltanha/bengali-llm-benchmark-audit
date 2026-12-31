"""Check live downloads against manifest.json and new Min-K% scores against the published pilot.
Run after:
  python3 01_download_data.py
  python3 02_min_k_prob.py --model Qwen/Qwen2.5-1.5B-Instruct --bench data/boolq_bn --limit 20
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks import HF_SOURCES, SEED, load_items

TOLERANCE = 0.05  # the pilot ran in float16 on a GPU, so small differences are expected
failures = []


def report(title, message, ok=True):
    print(f"::{'notice' if ok else 'error'} title={title}::{message}" if os.getenv("GITHUB_ACTIONS")
          else f"[{'ok' if ok else 'FAIL'}] {title}: {message}")
    if not ok:
        failures.append(title)


# 1. The live datasets still have the sizes that were frozen.
with open("manifest.json") as f:
    frozen = json.load(f)["benchmarks"]
with open("data/download_manifest.json") as f:
    live = json.load(f)["benchmarks"]
sizes = {n: (live[n]["n_total"], frozen[n]["n_total"]) for n in HF_SOURCES}
report("Dataset sizes", "; ".join(f"{n} {a} (frozen {z})" for n, (a, z) in sizes.items()),
       all(a == z for a, z in sizes.values()))

# 2. No item has a blank question or option.
blank = {n: sum(not str(i["question"]).strip() or not all(o.strip() for o in i["options"])
                for i in load_items(f"data/{n}")) for n in live}
report("Items with blank text", "; ".join(f"{n} {k}" for n, k in blank.items()), not any(blank.values()))

# 3. New Min-K% scores match the pilot's.
new = pd.read_csv("outputs/Qwen__Qwen2.5-1.5B-Instruct/boolq_bn/mink.csv")
both = new.merge(pd.read_csv("pilot_data/mink_items.csv"), on="id", suffixes=("_new", "_pilot"))
for k in ("mink_10", "mink_20"):
    diff = (both[f"{k}_new"] - both[f"{k}_pilot"]).abs()
    report(f"{k} vs pilot", f"{len(both)} shared items, largest difference {diff.max():.4f}, "
           f"mean {diff.mean():.4f}", len(both) > 0 and diff.max() <= TOLERANCE)

# 4. Pilot questions share passages, so also give an interval that resamples whole passages.
passages = {i["id"]: i["passage"] for i in load_items("data/boolq_bn")}
pilot = pd.read_csv("pilot_data/accuracy_items.csv")
pilot["passage"] = pilot["id"].map(passages)
groups = pilot.groupby("passage")["correct"].agg(["sum", "count"]).to_numpy()
draws = np.random.default_rng(SEED).integers(0, len(groups), (10000, len(groups)))
resampled = groups[draws].sum(axis=1)
lo, hi = np.quantile(resampled[:, 0] / resampled[:, 1], [0.025, 0.975])
report("Pilot passages", f"test split has {len(set(passages.values()))} passages for {len(passages)} questions; "
       f"pilot has {len(groups)} for {len(pilot)}, up to {groups[:, 1].max()} questions each")
report("Pilot accuracy interval", f"{pilot['correct'].mean():.3f}, 95% CI resampling passages [{lo:.3f}, {hi:.3f}]")

sys.exit(1 if failures else 0)
