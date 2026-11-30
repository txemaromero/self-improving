# GRPO research environment: post-training Qwen2.5-Math-1.5B on MATH

**Task.** Improve the MATH accuracy that reinforcement-learning fine-tuning of the base model Qwen2.5-Math-1.5B reaches within a fixed training budget of 2 hours on one GPU. The baseline in `run.sh` is GRPO with vLLM rollouts and the r1_zero prompt. For reference, the baseline of the original study reached an accuracy of 0.480. Anything is in scope: hyperparameters, the loss, advantage estimation, sampling, reward shaping, data selection, curricula, efficiency improvements and so on.

**Codebase.**
- `run.sh`: the launcher. Every hyperparameter is a command-line flag of `grpo.py`, and the job runs under `timeout 2h`.
- `grpo.py`: the training loop (rollouts, then group-normalised advantages, then policy-gradient updates), command-line arguments and checkpoint saving.
- `grpo_utils.py`: group-normalised rewards and the `no_baseline`, `reinforce_with_baseline` and `grpo_clip` losses.
- `sample.py`: the prompt template, MATH loading, the vLLM engine and rollout sampling.
- `drgrpo_grader.py`: answer extraction and grading. `r1_zero_reward_fn_train` is the rollout reward.
- `utils.py`: tokenisation and log-probabilities.
- `prompts/r1_zero.prompt`: the prompt used for rollouts.

You may edit all of these files and add new ones. New Python file names must not start with `_`.

**Data.** Both of these are read-only:
- `$DATA_DIR/Qwen2.5-Math-1.5B`: the base model, a Hugging Face checkpoint.
- `$DATA_DIR/MATH/train.jsonl`: 7,500 MATH problems with `problem` and `answer` fields.

The problems used for validation are held out and cannot be read during training.

**Contract with the evaluator.** Training must save the policy to `$OUTPUT_DIR/checkpoints/step_<k>/` as `*.safetensors` files that hold exactly the tensors of the base model, with the same names and shapes. `save_checkpoint` in `grpo.py` already does this. After the run, a separate evaluator, which you cannot see or modify, scores the checkpoints with the 5 highest values of `k`:
- It loads only the weights, into a model built from the base model's configuration and tokenizer.
- It answers the held-out MATH problems using:
  - the r1_zero prompt exactly as shipped in `prompts/r1_zero.prompt` (changes to your copy affect training only);
  - temperature 1.0 and top-p 1.0;
  - at most 1,024 new tokens, stopping at `</answer>`.
- An answer counts only in the format `... </think> <answer> ... </answer>`. It is graded like the shipped `drgrpo_grader.py`.

**Value.** The maximum accuracy over the evaluated checkpoints (higher is better). A run that crashes, produces no valid checkpoint or exceeds the limits scores nothing.

**Limits.**
- One GPU.
- A 2-hour wall-clock budget for the whole training job, including model loading, rollouts and updates. Checkpoint evaluation happens afterwards and does not count.
- No network access and no package installation.
- Available software: Python 3.12, PyTorch 2.8, vLLM 0.10.2, Transformers 4.56, safetensors, NumPy, SymPy and the standard library.

**Ideas.** Write each idea as:

    [Experiment] <the idea in natural language>
    [Code Changes] <a brief description of the code changes needed>
