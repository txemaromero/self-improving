#!/usr/bin/env bash
# Launcher of the nanogpt environment (editable). Hyperparameters live in the Hyperparameters class of
# train_gpt2.py. One process per GPU (8 GPUs in this environment, thesis §4.2.1 L2957); the script stops
# itself after 25 minutes of training (L2963–2964) and exports its final weights to $OUTPUT_DIR/final.
# DATA_DIR is the read-only directory with the FineWeb shards (GPT-2 tokens).
set -euo pipefail
PY="${PYTHON:-python}"
export DATA_DIR="${DATA_DIR:-${CSIA_ENV_DATA:?set DATA_DIR or CSIA_ENV_DATA}/nanogpt/public}"
export OUTPUT_DIR="${OUTPUT_DIR:-output}"
NPROC="${NPROC_PER_NODE:-$("$PY" -c 'import torch; print(torch.cuda.device_count())')}"

"$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" train_gpt2.py
