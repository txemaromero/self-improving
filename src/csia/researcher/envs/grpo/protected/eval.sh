#!/usr/bin/env bash
# Protected evaluation of the grpo environment (thesis §4.2.1, L2984–2987). The executor never sees or edits
# this directory; it runs from a read-only, hash-verified copy outside the code tree with PROTECTED_DIR,
# CODE_DIR, OUTPUT_DIR and RESULT_PATH set. DATA_DIR holds the base model (read-only); HELDOUT_DIR holds the
# held-out MATH split and is mounted for this step only. No candidate code is imported.
set -euo pipefail
: "${PROTECTED_DIR:?}" "${OUTPUT_DIR:?}" "${RESULT_PATH:?}"
DATA_DIR="${DATA_DIR:-${CSIA_ENV_DATA:?set DATA_DIR or CSIA_ENV_DATA}/grpo/public}"
HELDOUT_DIR="${HELDOUT_DIR:-${CSIA_ENV_DATA:?set HELDOUT_DIR or CSIA_ENV_DATA}/grpo/heldout}"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

exec "${PYTHON:-python}" -I "$PROTECTED_DIR/_evaluate.py" \
  --config "$PROTECTED_DIR/eval_config.json" \
  --checkpoints "$OUTPUT_DIR/checkpoints" \
  --base-model "$DATA_DIR/Qwen2.5-Math-1.5B" \
  --test-file "$HELDOUT_DIR/MATH/test.jsonl" \
  --out "$RESULT_PATH"
