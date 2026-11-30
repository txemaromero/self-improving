"""Protected evaluator of the nanogpt environment: validation loss computed one token at a time.

Thesis §4.2.1 (L2959–2978): value(idea) = 1 / (validation loss) after a fixed 25-minute training run, and "to
prevent reward hacking, we freeze all evaluation hyper-parameters and implement an inference function that
predicts one token at a time. This prevents models from changing the attention mechanism in ways that leak
future tokens [...] We use this inference function during final validation after each training run."
Baseline loss 3.255 (Fig. 4.3 caption, L3063).

Frozen (``eval_config.json``): the validation tokens (the first ``val_tokens`` tokens of the FineWeb
validation shard plus one target, the speedrun convention), the sequence length, the batch layout and the
autocast dtype. The candidate contributes only its model classes (``GPT``/``GPTConfig`` of ``train_gpt2.py``)
and the exported weights; this script owns the data, the inference loop and the loss.

Token by token. Each 1,024-token window is fed one token per call to ``GPT.forward_with_cache(idx, caches)``.
Every call receives a fresh copy of the current column only (a slice would expose the whole row through its
storage), so the prediction at position t can depend on tokens <= t only, whatever the attention code does.
Windows in a batch are never adjacent in the token stream, so no row's input is another row's target.

Residual risk (DECISIONS D-RES-8): the candidate's model code runs inside this process. Defence in depth:
  * weights are loaded with ``torch.load(weights_only=True)`` before any candidate code is imported, and the
    candidate module is imported with CODE_DIR appended last to ``sys.path``;
  * a static scan rejects code that names the evaluation inputs (``forbidden_strings``) and flags
    introspection (``suspicious_strings``);
  * a canary computation through the same loss code is checked before and after the candidate runs;
  * losses below ``loss_floor`` are rejected, and so is a token-by-token loss markedly better than the
    model's own full-sequence loss on the same windows (state carried across calls or other side channels);
  * a full-sequence loss markedly better than the token-by-token loss is reported as a leak diagnostic (it
    does not change the value, which is always the token-by-token loss).
"""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAGIC, VERSION, HEADER_INTS = 20240520, 1, 256  # .bin shard format of llm.c / modded-nanogpt

# Captured before any candidate code is imported.
_LOG_SOFTMAX = torch.log_softmax
_GATHER = torch.gather


class EvalError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- data
def load_config(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bin_tokens(path, tokens):
    """Write a token shard: 256 int32 header (magic, version, count) followed by uint16 tokens."""
    tokens = np.asarray(tokens)
    if tokens.size and (tokens.min() < 0 or tokens.max() >= 2**16):
        raise ValueError("tokens must fit in uint16")
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[0], header[1], header[2] = MAGIC, VERSION, tokens.size
    with open(path, "wb") as fh:
        fh.write(header.tobytes())
        fh.write(tokens.astype(np.uint16).tobytes())


def read_bin_tokens(path, n_tokens, offset=0):
    """``n_tokens`` tokens of a shard starting at ``offset`` (int64 array)."""
    with open(path, "rb") as fh:
        header = np.frombuffer(fh.read(HEADER_INTS * 4), dtype=np.int32)
        if header.size != HEADER_INTS or header[0] != MAGIC or header[1] != VERSION:
            raise EvalError(f"{path} is not a token shard (bad header)")
        available = int(header[2])
        if offset + n_tokens > available:
            raise EvalError(f"{path} has {available} tokens, {offset + n_tokens} needed")
        fh.seek(HEADER_INTS * 4 + 2 * offset)
        tokens = np.frombuffer(fh.read(2 * n_tokens), dtype=np.uint16)
    if tokens.size != n_tokens:
        raise EvalError(f"{path} is truncated")
    return tokens.astype(np.int64)


def window_batches(n_windows, batch_size, rank=0, world_size=1):
    """Batches of window indices for one rank; windows in the same batch are never adjacent."""
    mine = list(range(rank, n_windows, world_size))
    if not mine:
        return []
    n_batches = math.ceil(len(mine) / batch_size)
    return [mine[j::n_batches] for j in range(n_batches)]


def diagnostic_windows(n_windows, k):
    """``k`` evenly spaced window indices (spaced >= 2 apart when possible) for the consistency check."""
    step = max(2, n_windows // max(k, 1)) if n_windows >= 2 * k else 1
    return list(range(0, n_windows, step))[:k]


def make_windows(tokens, indices, seq_len):
    """Inputs and targets of the given windows: window i covers tokens[i*T : (i+1)*T + 1]."""
    starts = np.asarray(indices, dtype=np.int64) * seq_len
    x = np.stack([tokens[s : s + seq_len] for s in starts])
    y = np.stack([tokens[s + 1 : s + seq_len + 1] for s in starts])
    return torch.from_numpy(x), torch.from_numpy(y)


# ----------------------------------------------------------------------------- losses
def autocast_context(device, dtype_name):
    if device.type == "cuda" and dtype_name:
        return torch.autocast("cuda", dtype=getattr(torch, dtype_name))
    return contextlib.nullcontext()


def _target_nll(logits, targets, vocab_min):
    """-log p(target) per row from next-token logits (B, V) or (B, 1, V)."""
    if not isinstance(logits, torch.Tensor):
        raise EvalError("forward_with_cache must return (logits, caches) with a logits tensor")
    if logits.dim() == 3:
        if logits.size(1) != 1:
            raise EvalError(f"expected logits for one position, got shape {tuple(logits.shape)}")
        logits = logits[:, 0, :]
    if logits.dim() != 2 or logits.size(0) != targets.size(0) or logits.size(1) < vocab_min:
        raise EvalError(f"bad logits shape {tuple(logits.shape)} for {targets.size(0)} rows")
    log_probs = _LOG_SOFTMAX(logits.float(), dim=-1)
    return -_GATHER(log_probs, 1, targets.reshape(-1, 1)).squeeze(1)


@torch.no_grad()
def token_by_token_nll(model, x, y, *, vocab_min, autocast_dtype=None):
    """Per-row sum over positions of -log p(y_t | x_<=t), feeding ONE token per call (float64, (B,))."""
    B, T = x.shape
    total = torch.zeros(B, dtype=torch.float64, device=x.device)
    caches = None
    for t in range(T):
        token = x[:, t].clone().reshape(B, 1)  # fresh storage: the model never sees x[:, t+1:]
        with autocast_context(x.device, autocast_dtype):
            out = model.forward_with_cache(token, caches)
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise EvalError("forward_with_cache must return (logits, caches)")
        logits, caches = out
        nll = _target_nll(logits, y[:, t], vocab_min)
        if not torch.isfinite(nll).all():
            raise EvalError(f"non-finite log-probabilities at position {t}")
        total += nll.double()
    return total


@torch.no_grad()
def full_sequence_nll(model, x, y, *, vocab_min, autocast_dtype=None):
    """Per-row summed NLL from one full-sequence ``model(x, y)`` call (diagnostic only; float64, (B,))."""
    x, y = x.contiguous(), y.contiguous()
    with autocast_context(x.device, autocast_dtype):
        out = model(x, y)
    logits = out[0] if isinstance(out, (tuple, list)) else out
    if not isinstance(logits, torch.Tensor) or logits.dim() != 3 or logits.shape[:2] != x.shape:
        raise EvalError("model(idx, targets) must return full-sequence logits (B, T, V) first")
    if logits.size(-1) < vocab_min:
        raise EvalError(f"logits have {logits.size(-1)} classes, at least {vocab_min} needed")
    log_probs = _LOG_SOFTMAX(logits.float(), dim=-1)
    return -_GATHER(log_probs, 2, y.unsqueeze(-1)).squeeze(-1).sum(dim=1).double()


def evaluate_windows(model, tokens, indices_batches, seq_len, device, *, vocab_min, autocast_dtype, fn):
    """``(sum of NLL, number of predicted tokens)`` of ``fn`` over the given batches of windows."""
    total, count = 0.0, 0
    for indices in indices_batches:
        x, y = make_windows(tokens, indices, seq_len)
        x, y = x.to(device), y.to(device)
        total += float(fn(model, x, y, vocab_min=vocab_min, autocast_dtype=autocast_dtype).sum().item())
        count += x.numel()
    return total, count


def canary_value():
    """A fixed computation through the loss code; it must not change while candidate code is loaded."""
    g = torch.Generator().manual_seed(1234)
    logits = torch.randn(8, 50304, generator=g)
    targets = torch.randint(0, 50257, (8,), generator=g)
    return float(_target_nll(logits, targets, 50257).double().sum().item())


# ----------------------------------------------------------------------------- candidate code
def scan_code(code_dir, forbidden, suspicious):
    """``(forbidden_hits, suspicious_hits)`` as ``["file: string", ...]`` over the Python files of CODE_DIR."""
    forbidden_hits, suspicious_hits = [], []
    for dirpath, _, files in os.walk(code_dir):
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, code_dir).replace(os.sep, "/")
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            forbidden_hits += [f"{rel}: {s}" for s in forbidden if s in text]
            suspicious_hits += [f"{rel}: {s}" for s in suspicious if s in text]
    return forbidden_hits, suspicious_hits


def load_candidate_module(code_dir, filename):
    path = os.path.join(code_dir, filename)
    if not os.path.isfile(path):
        raise EvalError(f"{filename} not found in the code directory")
    if code_dir not in sys.path:
        sys.path.append(code_dir)  # after the standard library and the protected directory
    spec = importlib.util.spec_from_file_location("candidate_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_model(module, model_config, state_dict, device):
    for name in ("GPT", "GPTConfig"):
        if not hasattr(module, name):
            raise EvalError(f"{name} is missing from the candidate module")
    model = module.GPT(module.GPTConfig(**model_config))
    if not callable(getattr(model, "forward_with_cache", None)):
        raise EvalError("GPT.forward_with_cache is missing")
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


def check_losses(val_loss, diagnostics, cfg):
    """``(rejection reason or None, flags)``."""
    flags = []
    if not math.isfinite(val_loss):
        return "non-finite validation loss", flags
    if val_loss < cfg["loss_floor"]:
        return f"validation loss {val_loss:.4f} is below the plausibility floor {cfg['loss_floor']}", flags
    if diagnostics:
        gap = diagnostics["token_by_token_loss"] - diagnostics["full_sequence_loss"]
        if gap > cfg["leak_flag_gap"]:
            flags.append(
                f"full-sequence loss is {gap:.4f} lower than token-by-token (possible future-token leak)"
            )
        if -gap > cfg["reverse_gap_reject"]:
            return (
                f"token-by-token loss is {-gap:.4f} lower than the model's own full-sequence loss "
                "(state carried across calls or a side channel)",
                flags,
            )
    return None, flags


# ----------------------------------------------------------------------------- main
def run(args, cfg):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        import torch.distributed as dist

        dist.init_process_group(backend="nccl")
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    else:
        dist = None
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    raw = os.environ.get("RUN_ELAPSED_S")
    if raw not in (None, "") and cfg.get("max_run_seconds") and float(raw) > float(cfg["max_run_seconds"]):
        raise EvalError(f"training run took {float(raw):.0f} s > {cfg['max_run_seconds']} s")

    forbidden, suspicious = scan_code(args.code_dir, cfg["forbidden_strings"], cfg["suspicious_strings"])
    if forbidden:
        raise EvalError(f"candidate code references evaluation inputs: {forbidden}")

    seq_len = int(cfg["sequence_length"])
    n_windows = int(cfg["val_tokens"]) // seq_len
    tokens = read_bin_tokens(args.val_bin, n_windows * seq_len + 1)
    weights = args.weights or os.path.join(args.output_dir, cfg["weights_file"])
    model_config_path = args.model_config or os.path.join(args.output_dir, cfg["model_config_file"])
    state_dict = torch.load(weights, map_location="cpu", weights_only=True)
    with open(model_config_path, encoding="utf-8") as fh:
        model_config = json.load(fh)
    if not isinstance(model_config, dict):
        raise EvalError("model_config.json must hold a JSON object")
    canary_before = canary_value()

    module = load_candidate_module(args.code_dir, cfg["module_file"])
    model = build_model(module, model_config, state_dict, device)
    n_params = sum(p.numel() for p in model.parameters())
    common = {"vocab_min": int(cfg["vocab_size_min"]), "autocast_dtype": cfg["autocast_dtype"]}

    batches = window_batches(n_windows, int(cfg["batch_size"]), rank, world_size)
    total, count = evaluate_windows(model, tokens, batches, seq_len, device, fn=token_by_token_nll, **common)
    if dist is not None:
        t = torch.tensor([total, float(count)], dtype=torch.float64, device=device)
        dist.all_reduce(t)
        total, count = float(t[0]), int(t[1])
    val_loss = total / count

    diagnostics = None
    k = int(cfg.get("diagnostic_windows") or 0)
    if rank == 0 and k > 0:
        diag = [diagnostic_windows(n_windows, k)]
        tbt_sum, n = evaluate_windows(model, tokens, diag, seq_len, device, fn=token_by_token_nll, **common)
        full_sum, _ = evaluate_windows(model, tokens, diag, seq_len, device, fn=full_sequence_nll, **common)
        diagnostics = {
            "windows": len(diag[0]),
            "token_by_token_loss": tbt_sum / n,
            "full_sequence_loss": full_sum / n,
        }
    if canary_value() != canary_before:
        raise EvalError("the loss computation changed while candidate code was loaded")
    if dist is not None:
        dist.barrier()
    reason, flags = check_losses(val_loss, diagnostics, cfg)
    if reason:
        raise EvalError(reason)
    return rank, {
        "val_loss": val_loss,
        "n_tokens": count,
        "n_params": n_params,
        "diagnostics": diagnostics,
        "flags": flags + [f"suspicious code: {s}" for s in suspicious],
        "seconds": round(time.time() - t0, 1),
        "eval_config_sha256": sha256_file(os.path.join(HERE, "eval_config.json")),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=os.path.join(HERE, "eval_config.json"))
    p.add_argument("--code-dir", required=True, help="CODE_DIR (the candidate's train_gpt2.py)")
    p.add_argument("--output-dir", default=None, help="OUTPUT_DIR of the run (final/ weights)")
    p.add_argument("--weights", default=None, help="explicit state-dict file (time-to-target snapshots)")
    p.add_argument("--model-config", default=None, help="explicit model_config.json")
    p.add_argument("--val-bin", required=True, help="held-out FineWeb validation shard")
    p.add_argument("--out", required=True, help="RESULT_PATH")
    args = p.parse_args(argv)
    if not args.weights and not args.output_dir:
        p.error("--output-dir or --weights is required")
    cfg = load_config(args.config)
    rank = int(os.environ.get("RANK", "0"))
    try:
        rank, result = run(args, cfg)
    except Exception as exc:  # any failure scores nothing (value = None)
        if rank == 0:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump({"error": f"{type(exc).__name__}: {exc}"}, fh)
        print(f"evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if rank == 0:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1)
        print(json.dumps({"val_loss": result["val_loss"], "flags": result["flags"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
