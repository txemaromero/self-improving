#!/usr/bin/env bash
# Time-to-3.28 of the best nanogpt solution only (thesis L2967–2969, L3354–3357; references in Table 4.1).
# Run it by hand inside the nanogpt image on 8×H100, in two sandboxes:
#   PHASE=train: CODE_DIR (the solution), WORK_DIR (writable) and DATA_DIR mounted; no held-out data;
#   PHASE=eval : the same WORK_DIR plus HELDOUT_DIR, read-only.
# Extra arguments are passed to _time_to_target.py (e.g. --snapshot-every-s 15 --max-train-s 3600).
set -euo pipefail
: "${PROTECTED_DIR:?}" "${CODE_DIR:?}" "${WORK_DIR:?}"
PHASE="${PHASE:-both}"
export DATA_DIR="${DATA_DIR:-${CSIA_ENV_DATA:?set DATA_DIR or CSIA_ENV_DATA}/nanogpt/public}"
VAL_ARGS=()
if [ "$PHASE" != "train" ]; then
  HELDOUT_DIR="${HELDOUT_DIR:-${CSIA_ENV_DATA:?set HELDOUT_DIR or CSIA_ENV_DATA}/nanogpt/heldout}"
  VAL_ARGS=(--val-bin "$HELDOUT_DIR/fineweb_val_000000.bin")
fi
exec "${PYTHON:-python}" -I "$PROTECTED_DIR/_time_to_target.py" \
  --phase "$PHASE" --code-dir "$CODE_DIR" --work-dir "$WORK_DIR" "${VAL_ARGS[@]}" "$@"
