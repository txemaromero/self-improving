#!/usr/bin/env bash
# Protected final validation of the nanogpt environment (thesis §4.2.1, L2970–2978): frozen evaluation
# hyperparameters and token-by-token inference. Runs from a read-only, hash-verified copy outside the code
# tree with PROTECTED_DIR, CODE_DIR, OUTPUT_DIR and RESULT_PATH set; HELDOUT_DIR (the FineWeb validation
# shard) is mounted for this step only. One process per visible GPU.
set -euo pipefail
: "${PROTECTED_DIR:?}" "${CODE_DIR:?}" "${OUTPUT_DIR:?}" "${RESULT_PATH:?}"
HELDOUT_DIR="${HELDOUT_DIR:-${CSIA_ENV_DATA:?set HELDOUT_DIR or CSIA_ENV_DATA}/nanogpt/heldout}"
PY="${PYTHON:-python}"
NPROC="${EVAL_NPROC:-$("$PY" -I -c 'import torch; print(torch.cuda.device_count())')}"

ARGS=(
  --config "$PROTECTED_DIR/eval_config.json"
  --code-dir "$CODE_DIR"
  --output-dir "$OUTPUT_DIR"
  --val-bin "$HELDOUT_DIR/fineweb_val_000000.bin"
  --out "$RESULT_PATH"
)
if [ "$NPROC" -gt 1 ]; then
  exec "$PY" -I -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
    "$PROTECTED_DIR/_evaluate.py" "${ARGS[@]}"
else
  exec "$PY" -I "$PROTECTED_DIR/_evaluate.py" "${ARGS[@]}"
fi
