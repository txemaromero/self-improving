#!/usr/bin/env bash
# Launcher of the toy environment: hyperparameters live here and are editable (as run_job.sh in the
# thesis' environments, DECISIONS D-RES-8). $PYTHON is the sandbox interpreter.
set -euo pipefail
"${PYTHON:-python}" train.py \
  --hidden 8 \
  --activation sigmoid \
  --lr 0.05 \
  --epochs 10 \
  --batch_size 128
