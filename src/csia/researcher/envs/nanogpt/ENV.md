# nanoGPT research environment: pre-training GPT-2 124M on FineWeb

**Task.** Lower the validation loss that a GPT-2-style language model reaches on FineWeb after a fixed 25 minutes of training on 8 GPUs. The baseline (`run.sh` and `train_gpt2.py` as shipped) is the llm.c-derived baseline of the nanoGPT speedrun: GPT-2 124M with RMSNorm, tied embeddings, AdamW and a linear warmup/decay schedule. For reference, its validation loss in the original study was 3.255. Anything is in scope: hyperparameters, the optimizer, the schedule, the architecture, initialisation, numerics, data loading, throughput and so on.

**Codebase.**
- `run.sh`: the launcher. It starts one process per GPU with `torchrun`.
- `train_gpt2.py`: the model (`GPT`, `GPTConfig`, `Block`, `CausalSelfAttention`, `MLP`), the data loader and the training loop. The hyperparameters are in the `Hyperparameters` class.

You may edit both files and add new Python files. Their names must not start with `_`.

**Data.** `$DATA_DIR/fineweb_train_*.bin` holds about 10.3B FineWeb tokens with the GPT-2 tokenizer, as uint16 after a 256-int32 header. `$DATA_DIR/fineweb_dev_*.bin` is a small split for in-loop monitoring. Both are read-only. The validation tokens that score the run are held out and cannot be read.

**Contract with the evaluator.**
- **Weights.** Training must write the final weights to `$OUTPUT_DIR/final/`:
  - `model.pt`: a `state_dict` loadable with `torch.load(..., weights_only=True)`;
  - `model_config.json`: the `GPTConfig` fields.

  `export_model` in `train_gpt2.py` already does this at the last step. The exported weights are the ones that get scored: to evaluate, for example, averaged weights, put them in the model before the export.
- **Evaluator.** After the run, a separate evaluator, which you cannot see or modify:
  - imports `GPT` and `GPTConfig` from your `train_gpt2.py`;
  - builds `GPT(GPTConfig(**model_config))` in each evaluation process (one per GPU), without DDP or `torch.compile`;
  - loads the weights and computes the validation loss with frozen settings: 1,024-token sequences, bfloat16 autocast, the mean cross-entropy over all positions.
- **Token-by-token inference.** The evaluator feeds the tokens one at a time through `GPT.forward_with_cache(idx, caches)`:
  - `idx` has shape `(batch, 1)`;
  - `caches` is `None` at the start of a sequence and afterwards whatever the previous call returned;
  - it must return `(logits, new_caches)`, with `logits` of shape `(batch, 1, vocab_size ≥ 50257)`.

  Keep `forward_with_cache` consistent with `forward` whenever you change the model.
- **Full-sequence forward.** `GPT.forward(idx, targets)` must keep returning `(logits for all positions, loss)`. It is used for a consistency check.
- **Rejections.** Runs whose token-by-token loss is implausibly low, or markedly lower than their own full-sequence loss, are rejected.

**Value.** 1 / (validation loss), so a lower loss is better. A run that crashes, does not export valid weights or exceeds the limits scores nothing.

**Limits.**
- 8 GPUs and 25 minutes of training wall-clock. `train_time_limit_s` counts training steps and excludes in-loop validation.
- The whole run, including compilation, is killed after 30 minutes.
- No network access and no package installation.
- Available software: Python 3.12, PyTorch 2.8 (with `torch.compile`), NumPy and the standard library.

**Ideas.** Write each idea as:

    [Experiment] <the idea in natural language>
    [Code Changes] <a brief description of the code changes needed>
