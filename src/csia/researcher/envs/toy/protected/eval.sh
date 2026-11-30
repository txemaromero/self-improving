#!/usr/bin/env bash
# Protected evaluation of the toy environment. The executor never sees or edits this file; it runs from a
# read-only, hash-verified copy outside the editable tree with CODE_DIR, OUTPUT_DIR and RESULT_PATH set.
set -euo pipefail
"${PYTHON:-python}" "$PROTECTED_DIR/evaluate.py" \
  --model "$OUTPUT_DIR/model.npz" \
  --data "$PROTECTED_DIR/data/val.npz" \
  --out "$RESULT_PATH"
