"""Tokenisation, log-probability and logging helpers for GRPO.

Own implementation (csia) in the layout of the thesis' baseline codebase, whose training script imports
``tokenize_prompt_and_output`` and ``get_response_log_probs`` from ``utils`` (App. C.1.2, L6713).
"""

import json
import os
import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_prompt_and_output(prompt_strs, output_strs, tokenizer):
    """Tokenise prompt + output pairs for next-token training.

    Each prompt and output is tokenised separately (no special tokens) and concatenated; the batch is
    right-padded. Returns a dict with
      * ``input_ids`` (B, L-1): the sequence without its last token;
      * ``labels`` (B, L-1): the sequence shifted left by one (the next-token targets);
      * ``response_mask`` (B, L-1) bool: True where the label is an output (response) token;
      * ``lengths`` (B,): number of valid (non-padding) label positions per row.
    """
    prompt_ids = tokenizer(list(prompt_strs), add_special_tokens=False)["input_ids"]
    output_ids = tokenizer(list(output_strs), add_special_tokens=False)["input_ids"]
    seqs = [p + o for p, o in zip(prompt_ids, output_ids)]
    max_len = max(len(s) for s in seqs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    full = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.bool)
    lengths = torch.zeros(len(seqs), dtype=torch.long)
    for i, (p, s) in enumerate(zip(prompt_ids, seqs)):
        full[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, len(p) : len(s)] = True
        lengths[i] = len(s) - 1
    return {
        "input_ids": full[:, :-1].contiguous(),
        "labels": full[:, 1:].contiguous(),
        "response_mask": mask[:, 1:].contiguous(),
        "lengths": lengths,
    }


def compute_entropy(logits):
    """Per-position entropy of the next-token distribution, (B, T, V) -> (B, T)."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return -(log_probs.exp() * log_probs).sum(dim=-1)


def get_response_log_probs(model, input_ids, labels, return_token_entropy=False):
    """Log-probabilities of ``labels`` under ``model`` given ``input_ids`` (right padding needs no mask)."""
    logits = model(input_ids=input_ids).logits.float()
    log_probs = torch.gather(logits, -1, labels.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    out = {"log_probs": log_probs}
    if return_token_entropy:
        with torch.no_grad():
            out["token_entropy"] = compute_entropy(logits)
    return out


def log_jsonl(path, record):
    """Append one JSON record to ``path`` (the training log read by humans; it is not used for scoring)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
