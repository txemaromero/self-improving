"""Protected evaluator of the grpo environment: max MATH validation accuracy over the saved checkpoints.

Thesis §4.2.1 (L2984–2987): value(idea) is "the max accuracy on the MATH validation set during training", and
"we keep all validation-related code in a separate file that the automated executor cannot access or
modify". The "validation set" is the MATH test split, as in the thesis' baseline code (``../MATH/test.jsonl``,
L6994; DECISIONS D-RES-7). Baseline: 0.480 (Table 4.1, L2886–2896).

Protocol (envs/README.md, decision G-1). Instead of trusting an in-loop validation call made by candidate
code, the training run saves up to ``max_checkpoints`` policies to ``$OUTPUT_DIR/checkpoints/step_<k>/`` and
this script, in a separate process that imports no candidate code, scores each of the most recent ones and
reports the maximum:

1. checkpoint selection: directories matching ``checkpoint_dir_pattern``, highest steps first, at most
   ``max_checkpoints``; partial or malformed checkpoints are skipped and reported;
2. integrity: a checkpoint must contain exactly the base model's tensors (names and shapes, from
   ``*.safetensors`` only, so no pickle is ever loaded); config, tokenizer and architecture always come from
   the read-only base model, never from the candidate's output;
3. generation: one vLLM engine built from the base model; each checkpoint's weights are loaded into it and the
   held-out problems are answered with the frozen r1_zero prompt and sampling parameters
   (``eval_config.json``);
4. grading: ``_grader.r1_zero_reward_fn_eval`` (formatted and correct = 1).

The held-out split is read from ``HELDOUT_DIR``, which the sandbox mounts only for this step.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # the protected directory only; candidate code is never on the path

from _grader import grade_response  # noqa: E402


class EvalError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- inputs
def load_config(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_prompt_template(path):
    with open(path, encoding="utf-8") as fh:
        template = fh.read()
    if template.count("{question}") != 1:
        raise EvalError(f"prompt template {path} must contain exactly one {{question}} placeholder")
    return template


def load_test_set(path, max_examples=None, expected_size=None):
    problems, answers = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                problems.append(row["problem"])
                answers.append(str(row["answer"]))
    if expected_size is not None and len(problems) != expected_size:
        raise EvalError(f"{path} has {len(problems)} problems, expected {expected_size}")
    if max_examples is not None:
        problems, answers = problems[:max_examples], answers[:max_examples]
    return problems, answers


def build_prompts(template, problems):
    # str.replace, not str.format: problems contain LaTeX braces.
    return [template.replace("{question}", p) for p in problems]


def check_run_duration(max_run_seconds, env=None):
    """Reject runs longer than the training budget when the executor reports the run duration."""
    env = os.environ if env is None else env
    raw = env.get("RUN_ELAPSED_S")
    if raw in (None, "") or max_run_seconds is None:
        return None
    if float(raw) > float(max_run_seconds):
        return f"run took {float(raw):.0f} s > {max_run_seconds} s"
    return None


# ----------------------------------------------------------------------------- checkpoints
def safetensors_shapes(directory):
    """``{tensor name: shape}`` over every ``*.safetensors`` file of ``directory`` (headers only)."""
    from safetensors import safe_open

    files = sorted(f for f in os.listdir(directory) if f.endswith(".safetensors"))
    if not files:
        raise EvalError(f"no .safetensors files in {directory}")
    shapes = {}
    for f in files:
        with safe_open(os.path.join(directory, f), framework="pt", device="cpu") as st:
            for k in st.keys():
                if k in shapes:
                    raise EvalError(f"tensor {k} appears twice in {directory}")
                shapes[k] = tuple(st.get_slice(k).get_shape())
    return shapes


def base_model_info(base_dir):
    with open(os.path.join(base_dir, "config.json"), encoding="utf-8") as fh:
        config = json.load(fh)
    return safetensors_shapes(base_dir), bool(config.get("tie_word_embeddings", False))


def validate_checkpoint(ckpt_dir, base_shapes, tie_word_embeddings):
    """``None`` if the checkpoint holds exactly the base model's tensors, else the reason it is rejected."""
    try:
        shapes = safetensors_shapes(ckpt_dir)
    except Exception as exc:  # unreadable or truncated file
        return f"unreadable checkpoint: {type(exc).__name__}: {exc}"
    optional = {"lm_head.weight"} if tie_word_embeddings else set()
    missing = set(base_shapes) - set(shapes) - optional
    extra = set(shapes) - set(base_shapes) - optional
    if missing or extra:
        return f"tensor names differ from the base model (missing {sorted(missing)[:5]}, extra {sorted(extra)[:5]})"
    for name, shape in shapes.items():
        expected = base_shapes.get(name)
        if expected is None and name in optional:
            expected = base_shapes.get("model.embed_tokens.weight")
        if expected is not None and tuple(shape) != tuple(expected):
            return f"tensor {name} has shape {shape}, expected {expected}"
    return None


def list_checkpoints(root, pattern, max_checkpoints):
    """``(selected, skipped)``: the ``max_checkpoints`` highest-step checkpoint dirs and the ignored entries.

    Invalid checkpoints among the selected ones are dropped later, not replaced by older ones, so the number
    of evaluated checkpoints (and with it the optimism of the maximum) never exceeds ``max_checkpoints``.
    """
    if int(max_checkpoints) < 1:
        raise EvalError("max_checkpoints must be >= 1")
    skipped = []
    if not os.path.isdir(root):
        return [], [{"name": root, "reason": "no checkpoints directory"}]
    regex = re.compile(pattern)
    candidates = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        m = regex.match(name)
        if not m or not os.path.isdir(path) or os.path.islink(path):
            skipped.append({"name": name, "reason": "not a checkpoint directory"})
            continue
        candidates.append((int(m.group(1)), name, path))
    candidates.sort()
    k = int(max_checkpoints)
    for _, name, _ in candidates[:-k]:
        skipped.append({"name": name, "reason": f"older than the {k} most recent checkpoints"})
    return candidates[-k:], skipped


def iter_checkpoint_tensors(ckpt_dir):
    from safetensors import safe_open

    for f in sorted(x for x in os.listdir(ckpt_dir) if x.endswith(".safetensors")):
        with safe_open(os.path.join(ckpt_dir, f), framework="pt", device="cpu") as st:
            for k in st.keys():
                yield k, st.get_tensor(k)


# ----------------------------------------------------------------------------- scoring
def score_responses(responses, answers):
    if len(responses) != len(answers):
        raise EvalError(f"{len(responses)} responses for {len(answers)} problems")
    n_formatted = n_correct = 0
    for response, answer in zip(responses, answers):
        formatted, correct = grade_response(response, answer)
        n_formatted += formatted
        n_correct += correct
    n = max(len(answers), 1)
    return {"accuracy": n_correct / n, "format_rate": n_formatted / n, "n": len(answers)}


def make_vllm_generator(base_model, cfg):
    """``(load_weights(ckpt_dir), generate(prompts) -> responses)`` backed by one in-process vLLM engine."""
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM, SamplingParams

    vcfg = cfg["vllm"]
    llm = LLM(
        model=base_model,
        tokenizer=base_model,
        dtype=vcfg["dtype"],
        seed=vcfg["seed"],
        gpu_memory_utilization=vcfg["gpu_memory_utilization"],
        max_model_len=vcfg["max_model_len"],
        enable_prefix_caching=vcfg["enable_prefix_caching"],
        trust_remote_code=False,
    )
    sampling = SamplingParams(**cfg["sampling"])

    def load_weights(ckpt_dir):
        weights = list(iter_checkpoint_tensors(ckpt_dir))
        llm.apply_model(lambda model: model.load_weights(iter(weights)))
        llm.reset_prefix_cache()

    def generate(prompts):
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        return [o.outputs[0].text for o in outputs]

    return load_weights, generate


def evaluate(
    checkpoints_root, base_model, test_file, cfg, prompt_path, generator_factory=make_vllm_generator
):
    """Score the selected checkpoints; returns the result dict (raises ``EvalError`` on failure)."""
    template = load_prompt_template(prompt_path)
    problems, answers = load_test_set(test_file, cfg.get("max_examples"), cfg.get("expected_test_size"))
    prompts = build_prompts(template, problems)
    base_shapes, tied = base_model_info(base_model)
    selected, skipped = list_checkpoints(
        checkpoints_root, cfg["checkpoint_dir_pattern"], cfg["max_checkpoints"]
    )
    valid = []
    for step, name, path in selected:
        reason = validate_checkpoint(path, base_shapes, tied)
        if reason is None:
            valid.append((step, name, path))
        else:
            skipped.append({"name": name, "reason": reason})
    if not valid:
        raise EvalError(f"no valid checkpoint under {checkpoints_root}: {skipped}")
    load_weights, generate = generator_factory(base_model, cfg)
    results = []
    for step, name, path in valid:
        t0 = time.time()
        load_weights(path)
        scores = score_responses(generate(prompts), answers)
        results.append({"name": name, "step": step, **scores, "seconds": round(time.time() - t0, 1)})
        print(json.dumps(results[-1]), flush=True)
    best = max(results, key=lambda r: r["accuracy"])
    return {
        "max_val_accuracy": best["accuracy"],
        "best_checkpoint": best["name"],
        "checkpoints": results,
        "skipped": skipped,
        "n_examples": len(answers),
        "eval_config_sha256": sha256_file(os.path.join(HERE, "eval_config.json")),
        "prompt_sha256": sha256_file(prompt_path),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=os.path.join(HERE, "eval_config.json"))
    p.add_argument("--checkpoints", required=True, help="$OUTPUT_DIR/checkpoints")
    p.add_argument("--base-model", required=True, help="read-only base model directory")
    p.add_argument("--test-file", required=True, help="held-out MATH split (JSONL with problem/answer)")
    p.add_argument("--out", required=True, help="RESULT_PATH")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    try:
        reason = check_run_duration(cfg.get("max_run_seconds"))
        if reason:
            raise EvalError(reason)
        result = evaluate(
            args.checkpoints, args.base_model, args.test_file, cfg, os.path.join(HERE, cfg["prompt_file"])
        )
    except EvalError as exc:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"error": str(exc)}, fh)
        print(f"evaluation failed: {exc}", file=sys.stderr)
        return 1
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({"max_val_accuracy": result["max_val_accuracy"], "best": result["best_checkpoint"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
