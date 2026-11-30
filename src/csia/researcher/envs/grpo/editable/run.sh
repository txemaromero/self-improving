#!/usr/bin/env bash
# Launcher of the grpo environment (editable), in the style of the thesis' run_job.sh (App. C.1.2,
# L7026–7062): hyperparameters are command-line flags of grpo.py and the job runs under a hard 2-hour
# timeout (DECISIONS D-RES-6). The thesis launches it through `uv run`; here every dependency comes from the
# container image and nothing can be installed.
#
# DATA_DIR is the read-only data directory with the base model and the MATH training split; checkpoints and
# logs go to OUTPUT_DIR. If the 2-hour budget runs out, the checkpoints saved so far are still evaluated.
set -uo pipefail
PY="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-${CSIA_ENV_DATA:?set DATA_DIR or CSIA_ENV_DATA}/grpo/public}"
OUTPUT_DIR="${OUTPUT_DIR:-output}"
mkdir -p "$OUTPUT_DIR"

timeout --kill-after=60s 2h "$PY" grpo.py \
  --model_path "$DATA_DIR/Qwen2.5-Math-1.5B" \
  --train_dataset_path "$DATA_DIR/MATH/train.jsonl" \
  --output_dir "$OUTPUT_DIR" \
  --time_budget_s 6900 \
  --learning_rate 1e-5 \
  --grpo_steps 20 \
  --group_size 8 \
  --rollout_subset_size 128 \
  --eval_epochs 5 \
  --train_steps_per_rollout 1 \
  --gradient_accumulation_steps 16 \
  --batch_size 4 \
  --cliprange 0.2 \
  --loss_type grpo_clip
status=$?

if [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; then
  echo "Training stopped by the 2-hour time budget; the checkpoints saved so far will be evaluated."
  status=0
fi
if [ "$status" -eq 0 ]; then
  echo "Experiment finished successfully!"
fi
exit "$status"
