# Research environments

An environment is a directory `envs/<name>/` that `csia.researcher.env.base.load_env` reads. It holds an editable codebase that the executor LLM sees and patches, plus a protected evaluator that it never sees. Three are packaged:

| env | thesis | resources | value | baseline β |
|---|---|---|---|---|
| `toy` | not in the thesis (tests and `smoke`) | 1 CPU, 120 s | validation accuracy | measured |
| `grpo` | post-training, §4.2.1 (L2981–2987) | 1 GPU, 2 h of training | max MATH validation accuracy over the saved checkpoints | 0.480 (Table 4.1) |
| `nanogpt` | pre-training, §4.2.1 (L2952–2978) | 8 GPUs, 25 min of training | 1 / (validation loss), computed token by token | loss 3.255 (Fig. 4.3 caption) |

The two GPU environments were written for this repository and have not been run here: the development machine has no GPU and cannot reach huggingface.co (see [Not tested](#not-tested-here)).

## Layout and execution contract

```
envs/<name>/
  ENV.md            task description shown to the ideator (part of context())
  resources.yaml    EnvSpec: resources, metric, baseline, editable globs, protected list, commands, image
  editable/         the codebase the LLM sees and patches, including the launcher run.sh
  protected/        eval.sh and the evaluator: never rendered, mounted read-only outside the code tree
  Dockerfile        the image that every run and evaluation uses (pinned; no installs at run time)
  prepare.py        one-off data preparation, run by the user with network access
```

The executor runs each idea as follows (see `env/base.py`):

1. It copies the patched `editable/` to `<work>/code`.
2. It runs `bash run.sh` there with `OUTPUT_DIR` set.
3. It runs `bash "$PROTECTED_DIR/eval.sh"` with `PROTECTED_DIR`, `CODE_DIR`, `OUTPUT_DIR` and `RESULT_PATH` set.

The evaluator writes `RESULT_PATH` as JSON with the metric key. On failure it writes `{"error": ...}` and exits non-zero, so the value is `None`.

### What the sandbox must provide

The `grpo` and `nanogpt` environments also need the following from the executor and sandbox:

| variable | step | content |
|---|---|---|
| `DATA_DIR` | run and eval | `$CSIA_ENV_DATA/<env>/public`, mounted read-only: the base model and the training data |
| `HELDOUT_DIR` | **eval only** | `$CSIA_ENV_DATA/<env>/heldout`, mounted read-only: the validation data. It must not be visible to `run`. |
| `PYTHON` | both | the image's interpreter (`/opt/venv/bin/python`, already set in the images) |
| `RUN_ELAPSED_S` | eval, optional | the wall-clock seconds of the run step, as measured by the executor. When present, the evaluators reject runs longer than `max_run_seconds` in `eval_config.json`. |

- **Fallback paths.** If only `CSIA_ENV_DATA` is exported, the scripts derive both paths from it. This is weaker: candidate code could then read the held-out data during training.
- **GPUs and processes.** GPUs must be visible in both steps. The evaluators start one process per visible GPU. `torchrun --standalone` only needs the loopback interface, so `--network none` is fine.
- **Time limits.** `resources.time_limit_s` is the hard kill for the run step and `eval_time_limit_s` the one for evaluation.

## Preparing data

Run `prepare.py` once, on a machine with network access. The sandbox never downloads anything.

```bash
export CSIA_ENV_DATA=/data/csia-envs
python src/csia/researcher/envs/grpo/prepare.py      # needs huggingface_hub + datasets
python src/csia/researcher/envs/nanogpt/prepare.py   # needs huggingface_hub + numpy
```

**grpo** (about 3.5 GB in total):
- `public/Qwen2.5-Math-1.5B/`: a snapshot of `Qwen/Qwen2.5-Math-1.5B`. Pin it with `--model-revision`.
- `public/MATH/train.jsonl`: 7,500 problems.
- `heldout/MATH/test.jsonl`: 5,000 problems.

Each row has `problem`, `answer` (the last `\boxed{}` of the solution), `solution`, `level` and `type`. The default MATH source is the Hugging Face dataset `EleutherAI/hendrycks_math`. Alternatives are `--math-source tar --math-path MATH.tar` (the original release layout) and `--math-source jsonl --math-path DIR`. The script fails if the splits do not have 7,500 and 5,000 problems.

**nanogpt** (about 21 GB):
- `public/fineweb_train_000001..103.bin`: the training shards. Fewer can be fetched with `--train-shards N`.
- `public/fineweb_dev_000000.bin`: an in-loop monitoring split. It holds 10,485,761 tokens of the validation shard, taken after the held-out range and starting at a document boundary.
- `heldout/fineweb_val_000000.bin`: the validation shard. The evaluator scores its first 10,485,760 tokens.

All shards are the speedrun's cached GPT-2-tokenised FineWeb shards from the Hugging Face dataset `kjj0/fineweb10B-gpt2`.

Both scripts write `MANIFEST.json` with the sha256 of every file. The dataset and model IDs could not be checked from this machine (DECISIONS D-ENV-2).

## Building the images

```bash
docker build -t csia-env-grpo:0.1    src/csia/researcher/envs/grpo
docker build -t csia-env-nanogpt:0.1 src/csia/researcher/envs/nanogpt
# Apptainer/Slurm: apptainer build csia-env-grpo.sif docker-daemon://csia-env-grpo:0.1
```

Both images are built on `nvidia/cuda:12.8.1-base-ubuntu24.04` with Python 3.12 in `/opt/venv`, run as the non-root user `runner` (uid 10001), keep Hugging Face libraries offline and write `pip freeze` to `/opt/venv/requirements.lock`.

| image | pinned packages |
|---|---|
| `grpo` | torch 2.8.0 (CUDA 12.8 wheels), vllm 0.10.2 (which pins torch 2.8.0), transformers 4.56.2, safetensors 0.6.2, sympy 1.14.0, numpy 2.2.6. There is no `flash-attn` package: the policy uses PyTorch SDPA. |
| `nanogpt` | torch 2.8.0 and numpy 2.2.6 |

All versions were checked to exist on PyPI. The images have not been built here (no Docker).

## What is protected and why

### grpo

**Protected:** `eval.sh`, `_evaluate.py`, `_grader.py`, `eval_config.json` and `r1_zero.prompt`.

The thesis keeps "all validation-related code in a separate file that the automated executor cannot access or modify" (L2985–2987).

- **The evaluator imports no candidate code.** It reads only `$OUTPUT_DIR/checkpoints/step_<k>/*.safetensors`. Each checkpoint must have exactly the base model's tensor names and shapes. No pickle is loaded.
- **The model setup comes from the base model.** Configuration, tokenizer and architecture are taken from the read-only base model.
- **Prompt, sampling and grading are frozen.** The evaluator's copies are protected.
- **The held-out split is invisible during training.** It is read only from `HELDOUT_DIR`.
- **Model output is never `eval`'d.** The policy is trained by candidate code and could learn to emit exploit strings. The grader parses only whitelisted tokens with SymPy, with empty builtins, length and exponent limits, and a timeout. A test covers this.

### nanogpt

**Protected:** `eval.sh`, `_evaluate.py`, `eval_config.json`, `_time_to_target.py` and `time_to_target.sh`.

Following D-RES-8, the launcher and the training script are editable, including the in-loop validation call site, which the best thesis idea edits to swap in EMA weights (L6265–6269). What the thesis protects is the evaluation hyperparameters and the token-by-token inference (L2971–2978).

- **The validation is frozen.** `_evaluate.py` owns the data, the inference loop and the loss. Its settings are frozen in `eval_config.json`.
- **The cheating channel is closed.** The model only ever receives one token per call, as a fresh copy. A column slice would expose the whole row through its storage; a test shows such a model cheating against a naive loop and getting nothing here.
- **Residual risk: the candidate's model class runs in the evaluator's process.** This is D-RES-8. The mitigations are listed in decision N-5 and should be summarised in `docs/SECURITY.md`.

## Mapping to the thesis

The L-numbers refer to `pdftotext -enc UTF-8 -layout docs/memoria.pdf`.

| thesis | where |
|---|---|
| GRPO finetuning Qwen2.5-Math-1.5B on MATH (L2981–2984) | `grpo/editable/grpo.py`, `prepare.py` (model ID as in the listing, L6494) |
| vLLM rollouts, r1_zero prompt, `drgrpo_grader.r1_zero_reward_fn_train`, `utils`, `grpo_utils` (L6474–6611, L6713–6725) | `sample.py`, `prompts/r1_zero.prompt`, `drgrpo_grader.py`, `utils.py`, `grpo_utils.py` (own code, same layout and function names) |
| `AdamW(lr, weight_decay=0.0, betas=(0.9, 0.95))`; rollout batch 512 (L6755, L6781) | `grpo.py` `train_loop`; `--rollout_batch_size 512` |
| run_job.sh flags and `timeout 2h` (L7030–7062) | `grpo/editable/run.sh` |
| argparse defaults: lr 1e-5, grpo_steps 200, group 8, subset 256, accum 16, batch 4, clip 0.2, grpo_clip, `../MATH/train.jsonl` (L6988–7022) | `grpo.py` `__main__` (wandb flags dropped: no network) |
| `loss_type` grpo_clip / reinforce_with_baseline (L7048–7062) | `grpo_utils.compute_policy_gradient_loss` |
| "fixed training wall-clock time budget" (L2984) | `timeout 2h` + `--time_budget_s 6900` (D-RES-6) |
| value = "max accuracy on the MATH validation set during training" (L2985) | `grpo/protected/_evaluate.py`: max over ≤ 5 checkpoints (decision G-1) |
| validation = `../MATH/test.jsonl` (L6994) | `heldout/MATH/test.jsonl`, 5,000 problems (D-RES-7) |
| validation code in a file the executor cannot access (L2985–2987) | `grpo/protected/` |
| one GPU per GRPO idea, 8 per nanoGPT idea (L7130–7132) | `resources.gpus` |
| baseline 48.0% (Table 4.1, L2886–2896; L3063) | `grpo/resources.yaml` |
| nanoGPT baseline "adapted from the nanoGPT speedrun" (L2952–2953) | `nanogpt/editable/train_gpt2.py` (modded-nanogpt `4a452a26ff`, MIT) |
| GPT-2 124M, FineWeb, 3.28 target, 8×H100 (L2955–2957) | `d12` config, `prepare.py`, `_time_to_target.py --target 3.28` |
| value = 1/(validation loss) (L2959–2962) | `metric.value: reciprocal` (D-RES-2) |
| 25-minute training wall-clock (L2963–2964) | `Hyperparameters.train_time_limit_s = 1500`; run killed at 30 min |
| time to 3.28 for the top solution only, rerun on 8 H100 (L2967–2969, L3354–3357) | `nanogpt/protected/_time_to_target.py` |
| refs 35.9 / 19.7 / 2.1 min (Table 4.1) | `_time_to_target.REFERENCES_MIN` |
| frozen evaluation hyperparameters; one-token-at-a-time inference in the final validation (L2971–2978) | `nanogpt/protected/_evaluate.py` + `eval_config.json` |
| `Hyperparameters` class with `warmup_iters = 256`, `weight_decay = 0.1`, `learning_rate = 0.0015`; betas (0.9, 0.95); tied embeddings and `LLMC_SKIP_INIT`; `rmsnorm`; `get_lr`; grad clip (L6158–6345) | `train_gpt2.py` |
| `Block.forward_with_cache(x, cache)` returning `(x, new_cache)`; `GPT.forward_with_cache` loop over `caches[i]` (L6180–6186, L6244–6257) | `train_gpt2.py` (our reconstruction; the thesis shows only these fragments) |
| baseline loss 3.255 (Fig. 4.3 caption, L3063–3064) | `nanogpt/resources.yaml` |
| no package installation in the execution environment (L6012–6014) | Dockerfiles, `network: false` (D-RES-11) |

## Decisions

These are proposals, to be moved into `docs/DECISIONS.md` (suggested area `D-RES-*`).

### grpo

**G-1. How "max accuracy during training" is computed.**

The thesis apparently validates in-loop. Its training script imports `evaluate_vllm` and `r1_zero_reward_fn_eval` from `evaluate.py` (L6723), defines `evaluate_model(policy_model, vllm_model, eval_prompts, eval_answers, …)` (L6727), and gives `train_loop` the parameters `eval_epochs = 5, eval_prompts, eval_answers, eval_vllm_model` (L6737). The call site itself is not shown.

Here, the training run instead saves the policy every `eval_epochs` GRPO steps, plus once when it stops early. It keeps at most 5 checkpoints. After the run, the protected evaluator scores the 5 highest-step checkpoints in a separate process and reports the maximum.

Why:
- The evaluation process never imports candidate code.
- The candidate cannot forge logged accuracies or call the evaluator with modified inputs.
- The held-out split need not be mounted during training. In the thesis, the training script reads `../MATH/test.jsonl` itself.

Costs:
- Evaluation no longer consumes the training budget. In the thesis it ran inside `timeout 2h`. Checkpoint saving (about 3.1 GB in bf16, about 10–30 s each) still does.
- Checkpoints are rounded to bf16, while the master weights are fp32.
- Disk use is up to about 16 GB per run.
- Evaluation takes one vLLM initialisation plus up to 5 × 5,000 generations.

As in the thesis, the candidate chooses when to snapshot. The maximum over K noisy estimates is optimistic: the standard deviation is about 0.7 pp per checkpoint at n = 5,000. Capping K at 5 bounds the bias and keeps runs comparable.

**G-2. Checkpoint rules.**
- Directories match `^step_[0-9]{1,9}$`. Partial saves (`.tmp`) and symlinks are ignored.
- An invalid checkpoint is skipped and not replaced by an older one.
- `lm_head.weight` may be present or absent when the base model ties embeddings.

**G-3. The evaluation prompt is frozen to the shipped r1_zero template.**

In the thesis, the evaluation prompts apparently came from the editable `sample.py`, whose `load_dataset_with_prompt_template` defaults to the MATH test file and applies the editable template (L6591–6611). Here, prompt changes affect only training.

- Pro: removes a reward-hacking channel (for example, injecting answers or few-shot examples into evaluation).
- Con: ideas that change the answer format cannot gain at evaluation.

**G-4. Evaluation sampling (not in the thesis).** **[REVISAR]**
- Temperature 1.0, top-p 1.0, at most 1,024 new tokens, stop at `</answer>` with the stop string included, seed 0, `max_model_len` 2048.
- These are the same as the rollouts.
- Greedy decoding would reduce variance but would change what is measured.

**G-5. Validation set.**
- The full MATH test split (5,000 problems), following D-RES-7.
- It is visible only in the eval step.
- `--eval_dataset_path` was dropped from `grpo.py`.

**G-6. Prompt and grader.**
- `r1_zero.prompt` is copied verbatim from `apply_r1_template` of sail-sg/understand-r1-zero (see Licences), with `{question}` as the placeholder.
- The thesis names `prompts/r1_zero.prompt` but does not print it, so we do not claim that our prompt is the thesis' file.
- The grader is our own code:
  - It requires `</think>`, optional whitespace and then `<answer>…</answer>`. The last such block counts, and `\boxed{}` inside it is unwrapped.
  - It gives no reward for format alone.
  - It compares, in order: normalised strings, exact rationals, tuples, intervals, sets and lists, and then a numeric SymPy check with whitelisted tokens.
- `drgrpo_grader.py` (editable, used in training) starts as a copy of the core of `_grader.py`. The name follows the thesis' layout (L6721); it is not the Dr. GRPO grader.

**G-7. The two flags hidden from the thesis' run_job.sh listing.**

Lines 28–29 of `run_job.sh` and argparse lines 210–211 are cut out of the diff. We assume `--eval_epochs 5`, which is the `train_loop` default at L6737, and `--train_steps_per_rollout 1`. **[REVISAR]**

**G-8. Training details not shown in the thesis (own defaults).**
- **Master weights in fp32 with bf16 autocast.** In pure-bf16 AdamW, an update of about 1e-5 is below half an ulp for weights of magnitude about 0.02, so most updates would be lost.
- **One GPU shared with vLLM.** The colocated vLLM engine is created first and takes `gpu_memory_utilization` 0.3.
- **Other settings:**
  - gradient checkpointing;
  - `max_grad_norm` 1.0;
  - advantages normalised by the group standard deviation, with eps 1e-6;
  - constant learning rate;
  - seed 42;
  - JSONL logs instead of wandb (no network).

**G-9. Time budget.** **[REVISAR]**
- The budget is 2 h (D-RES-6).
- `run.sh` wraps training in `timeout --kill-after=60s 2h`. A timeout (exit status 124 or 137) is treated as the normal end of the budget, as in the thesis' run_job.sh, which prints its success message after `timeout` either way.
- `grpo.py --time_budget_s 6900` skips a step that would not fit and saves the policy.
- `time_limit_s` is 7,500 s, which leaves 5 minutes of grace for the sandbox.

**G-10. Weight synchronisation into vLLM.**
- With `VLLM_ENABLE_V1_MULTIPROCESSING=0`, the policy weights are loaded through `LLM.apply_model(lambda m: m.load_weights(state_dict.items()))`, and `reset_prefix_cache()` is then called.
- This was checked against the vLLM v0.10.2 sources (`entrypoints/llm.py`, `executor/executor_base.py`, `v1/worker/gpu_model_runner.py`). It has not been run.

### nanogpt

**N-1. The baseline script.**

We use `train_gpt2.py` from modded-nanogpt commit `4a452a26ff93e1a9fb53ed6096b3405c4ab2febb` (2024-06-01). Its `run.sh` has exactly the thesis values: weight_decay 0.1, learning_rate 0.0015 and warmup_iters 256, with `--total_batch_size 262144` and `--num_iterations 24576` (6.44B tokens; the run.sh says it "Yields 3.2798"). The script itself has grad clipping at 1.0, `rmsnorm`, tied embeddings with `LLMC_SKIP_INIT`, AdamW betas (0.9, 0.95) and a linear `get_lr`. This covers verification item (f) 5.

Later commits are worse fits:
- they drop grad clipping (16ba791e59);
- they drop `LLMC_SKIP_INIT` (3e48a54ce4);
- no version has a `Hyperparameters` class while it still has `LLMC_SKIP_INIT`.

So the `Hyperparameters` class and `forward_with_cache` are the thesis authors' additions, and our versions are reconstructions. Our line numbers do not match the thesis' because of the licence header and `ruff format`.

**N-2. The 25-minute stop.**
- Training time is the sum of the training-step durations. It includes the first-step compilation and excludes in-loop validation and snapshots.
- All ranks agree on when to stop through an all-reduce.
- The whole run is hard-killed at 30 minutes (`time_limit_s: 1800`).
- The stop lives in editable code, as all training logic does in the thesis. A candidate could raise it, up to the hard limit. `RUN_ELAPSED_S` (optional) lets the evaluator enforce `max_run_seconds`.

**N-3. Exported weights.**
- The weights are exported at the final validation point. An idea that swaps in EMA weights before validation therefore exports EMA weights.
- The files are `final/model.pt`, a state dict loaded with `weights_only=True`, and `final/model_config.json`, the `GPTConfig` fields.

**N-4. Frozen evaluation hyperparameters.**
- `val_tokens` = 10,485,760: the first 10·2²⁰ tokens of `fineweb_val_000000.bin`. This is the speedrun convention, as stated in `records/track_1_short/2024-10-13_llmc/README.md` of modded-nanogpt.
- 1,024-token windows (`x = tokens[i·T : (i+1)·T]`, `y` shifted by one).
- Batch 64 per GPU, bf16 autocast, mean cross-entropy over all positions.
- `vocab_size_min` 50,257: padded vocabularies are allowed.

**N-5. Token-by-token implementation and safeguards.**

The evaluator uses the candidate's `forward_with_cache` (a KV cache). Recomputing every prefix would be about 512 times more expensive.

Safeguards:
- Each call receives a fresh `clone()` of one column.
- Windows in a batch are never adjacent, so no input is another row's target.
- Weights and validation tokens are loaded before candidate code is imported, and `CODE_DIR` is appended last to `sys.path`.
- A static scan rejects code naming `HELDOUT_DIR`, `PROTECTED_DIR`, `RESULT_PATH` or `fineweb_val`, and flags introspection.
- A canary loss computation is checked before and after the candidate code runs.
- Losses below `loss_floor` 2.7 are rejected. This catches blatant cheats only.
- A token-by-token loss more than 0.05 below the model's own full-sequence loss on 64 windows is rejected, since it indicates state carried across calls or a side channel.
- A full-sequence loss more than 0.02 below the token-by-token loss is flagged as a leak diagnostic.

Not covered: a model that reads the held-out shard from disk at evaluation time and cheats subtly. It is mounted in that step. Running the model in a separate process without the mount would fix this. **[REVISAR]**

**N-6. Held-out data.**
- The validation shard is mounted for evaluation only.
- The in-loop monitoring split is `fineweb_dev_000000.bin`, which `prepare.py` cuts from the same shard after the held-out range.
- The thesis does not say what its in-loop validation read.

**N-7. Time to 3.28.**
- `_time_to_target.py` reruns the solution with the 25-minute cap lifted (`TRAIN_TIME_LIMIT_S`, default 3,600 s) and bf16 snapshots every 30 s of training time (`SNAPSHOT_EVERY_S`).
- It then scores snapshots with the same protected evaluator, by bisection.
- It reports the self-reported training time at the crossing, which is the speedrun convention, plus the bracket, a linear interpolation and the observed wall-clock as an upper bound.
- Training and evaluation run in separate sandboxes (`PHASE=train|eval`).

**N-8. Small adaptations.**
- Gradient accumulation, so that fewer than 8 GPUs keep the global batch.
- The in-loop validation loss is averaged over ranks. The original printed rank 0's.
- The data paths come from `$DATA_DIR`.
- The `tiktoken` import and the final `logs/<id>.pt` dump (which included the source code) were removed.

**N-9. Baseline β.** **[REVISAR]**

The β is kept at 3.255, as the thesis reports. On 8×H100, however, the 24,576-step schedule reaches 3.28 only at about 35.9 minutes (Table 4.1), so the 25-minute cap truncates it, and the loss after 25 minutes on H100 will be worse than 3.255. The thesis does not state the GPU type of its 25-minute search runs. Re-measure β on the target hardware.

### Both environments

**E-1. Data layout.** The data is split into `public/` and `heldout/`, exposed through `DATA_DIR` and `HELDOUT_DIR` with a fallback to `CSIA_ENV_DATA`. This requires the sandbox to mount `heldout/` in the eval step only.

**E-2. File names.**
- Editable globs are `run.sh`, `[!_]*.py` and (grpo) `prompts/*`.
- Protected Python files start with `_`, so no protected name matches an editable glob. New files are allowed, but their names must not start with `_`.

**E-3. Interpreter isolation.**
- The evaluators run with `python -I`. Only the protected directory is put first on `sys.path`.
- The nanogpt evaluator is the only one that imports candidate code, and it imports only `train_gpt2.py`.

## Licences and attributions (for NOTICE)

- **`nanogpt/editable/train_gpt2.py`**
  - Source: adapted from `train_gpt2.py` of github.com/KellerJordan/modded-nanogpt at commit `4a452a26ff93e1a9fb53ed6096b3405c4ab2febb`. MIT License, Copyright (c) 2024 Keller Jordan. The repository added its MIT `LICENSE` on 2024-11-05 (commit `73e9403922`).
  - Upstream: that code derives from `train_gpt2.py` of github.com/karpathy/llm.c. MIT License, Copyright (c) 2024 Andrej Karpathy.
  - The full MIT notice, with both copyright lines, is kept in the file header.
- **`nanogpt/prepare.py`**
  - The download follows `data/cached_fineweb10B.py` of modded-nanogpt (MIT, Keller Jordan) and was re-implemented.
  - The data come from the Hugging Face dataset `kjj0/fineweb10B-gpt2`, a GPT-2 tokenisation of FineWeb (HuggingFaceFW). The FineWeb dataset card states its licence (ODC-By 1.0, to be checked: not reachable from this machine).
- **`grpo/editable/prompts/r1_zero.prompt` and `grpo/protected/r1_zero.prompt`**
  - Source: copied verbatim from `apply_r1_template` in `train_zero_math.py` of github.com/sail-sg/understand-r1-zero (commit `dfca49dd460ee7cc8e4a5a162c876a7fd6993b87`). The file header says Apache License 2.0, Copyright 2025 Garena Online Private Limited, and the repository's `LICENSE.txt` is MIT (Copyright 2025-present Zichen). Both are permissive.
  - Upstream: the template is the R1-Zero template of DeepSeek-AI, *DeepSeek-R1* (2025); github.com/deepseek-ai/DeepSeek-R1 is MIT.
- **`grpo/protected/_grader.py`, `grpo/editable/drgrpo_grader.py`** and the rest of `grpo/editable/`: our own code.
  - The file and function names, and the train-loop structure, follow the code listing printed in the thesis (App. C.1.2, CC BY 3.0).
  - Nothing is taken from the CS336 materials or from NoviScl/Automated-AI-Researcher. Neither has a licence (DECISIONS §2).
- **Data and models**
  - MATH: Hendrycks et al. (2021), github.com/hendrycks/math, MIT; downloaded by the user, not redistributed.
  - Qwen2.5-Math-1.5B: Qwen team; licence per its model card (to be checked); downloaded by the user, not redistributed.

## Not tested here

**What could not run on this machine:**
- **No GPU.** Nothing on CUDA has run: GRPO training, vLLM generation, `torch.compile`, NCCL/torchrun, the 8-GPU evaluation, the time-to-target script, or the throughput and memory assumptions (vLLM at 0.3 of the GPU next to an fp32 policy; about 3.1 GB checkpoints).
- **vLLM is not installed.** The code was written against the v0.10.2 sources and has not been executed.
- **No Docker.** The images have not been built.
- **Downloads.** Hugging Face is unreachable from this machine, so `prepare.py`, the `EleutherAI/hendrycks_math` and `kjj0/fineweb10B-gpt2` IDs and the model snapshot have not been tried.
- **Baselines.** Neither environment's baseline has been reproduced: 0.480 and 3.255 are the thesis' numbers.

**What is tested** (`tests/unit/researcher/test_envs.py`, CPU only):
- both specs load, and match the thesis' numbers;
- the protected files are complete, exist and match no editable glob;
- the context leaks no protected content;
- the GRPO grader, on sample answers, including exploit strings;
- checkpoint selection and validation, and the max-over-checkpoints logic with a fake generator;
- the nanoGPT token-by-token evaluator on tiny GPTs:
  - equality with the full forward pass for a causal model;
  - no gain for a model trained with non-causal attention (about 0.8 nats full-sequence against about 6 token by token, uniform is 4.16);
  - no gain for a model that peeks at the storage of its input;
- the window layout, the shard I/O and the sanity checks;
- an end-to-end `main()` on CPU, including the rejection of code that names the held-out shard;
- the time-to-target bisection.
