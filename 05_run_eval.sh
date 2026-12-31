#!/usr/bin/env bash
# Accuracy evaluation with lm-evaluation-harness. Needs a GPU.
# Usage: bash 05_run_eval.sh [model ...]
#
# These are the harness's built-in Bangla tasks, scored on the harness's own splits:
#   - boolqa_bn uses the BoolQ-bn validation split; the pilot notebook uses the test split.
#   - bangla_mmlu uses the full test split; manifest.json freezes a 2,000-item subsample.
# Do not mix these numbers with the pilot's.
set -euo pipefail

MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
  MODELS=(
    "meta-llama/Llama-3.2-1B-Instruct"   # gated: accept the licence on Hugging Face first
    "meta-llama/Llama-3.2-3B-Instruct"   # gated
    "Qwen/Qwen2.5-1.5B-Instruct"
    "google/gemma-2-2b-it"               # gated
  )
fi
TASKS="bangla_mmlu,boolqa_bn,piqa_bn,bangla_commonsenseqa,openbookqa_bn"

for M in "${MODELS[@]}"; do
  OUT="outputs/${M//\//__}/harness"
  mkdir -p "$OUT"
  lm_eval --model hf \
    --model_args "pretrained=${M},dtype=float16" \
    --tasks "$TASKS" \
    --batch_size auto \
    --seed 20260727 \
    --log_samples \
    --output_path "$OUT"
done
