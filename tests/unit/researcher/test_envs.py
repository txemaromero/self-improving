"""The grpo and nanogpt research environments (thesis §4.2.1; envs/README.md).

Checks the environment specs against the thesis, the separation between editable and protected files, and the
CPU-testable logic of both protected evaluators: the GRPO answer grader and checkpoint handling (vLLM is
replaced by a fake generator), and the nanoGPT token-by-token validation on tiny randomly initialised GPTs.
No GPU, vLLM, network or prepared data is needed.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from csia.researcher.env.base import ENVS_ROOT, FILE_HEADER, build_context, iter_files, load_env

GRPO = ENVS_ROOT / "grpo"
NANOGPT = ENVS_ROOT / "nanogpt"


def _load_module(path: Path, name: str) -> types.ModuleType:
    """Import a standalone environment file by path without leaving its directory on ``sys.path``."""
    saved, saved_flag = list(sys.path), sys.dont_write_bytecode
    sys.path.insert(0, str(path.parent))
    sys.dont_write_bytecode = True  # keep __pycache__ out of the environment trees
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
        sys.dont_write_bytecode = saved_flag
    return module


@pytest.fixture(scope="module")
def grader() -> types.ModuleType:
    return _load_module(GRPO / "protected" / "_grader.py", "csia_test_grpo_grader")


@pytest.fixture(scope="module")
def train_grader() -> types.ModuleType:
    return _load_module(GRPO / "editable" / "drgrpo_grader.py", "csia_test_grpo_train_grader")


@pytest.fixture(scope="module")
def grpo_eval() -> types.ModuleType:
    return _load_module(GRPO / "protected" / "_evaluate.py", "csia_test_grpo_evaluate")


@pytest.fixture(scope="module")
def grpo_utils() -> types.ModuleType:
    return _load_module(GRPO / "editable" / "grpo_utils.py", "csia_test_grpo_utils")


@pytest.fixture(scope="module")
def nano_eval() -> types.ModuleType:
    return _load_module(NANOGPT / "protected" / "_evaluate.py", "csia_test_nanogpt_evaluate")


@pytest.fixture(scope="module")
def nano_train() -> types.ModuleType:
    return _load_module(NANOGPT / "editable" / "train_gpt2.py", "csia_test_nanogpt_train")


@pytest.fixture(scope="module")
def ttt() -> types.ModuleType:
    return _load_module(NANOGPT / "protected" / "_time_to_target.py", "csia_test_nanogpt_ttt")


# =============================================================================================== specs
@pytest.mark.parametrize("name", ["grpo", "nanogpt"])
def test_env_loads_and_protected_files_are_separate(name: str) -> None:
    env = load_env(name)
    assert env.spec.name == name
    assert not env.spec.resources.network
    protected = iter_files(env.protected_dir)
    assert sorted(env.spec.protected) == protected  # the list is complete
    for rel in env.spec.protected:
        assert (env.protected_dir / rel).is_file()
        assert not env.is_editable(rel), f"{rel} matches an editable glob"
    for rel in iter_files(env.editable_dir):
        assert env.is_editable(rel), f"{rel} is shipped but not editable"
    assert (env.editable_dir / "run.sh").is_file()
    assert (env.protected_dir / "eval.sh").is_file()
    assert "$PROTECTED_DIR/eval.sh" in env.spec.eval


@pytest.mark.parametrize("name", ["grpo", "nanogpt"])
def test_context_renders_without_protected_content(name: str) -> None:
    env = load_env(name)
    ctx = build_context(env)
    assert env.description().strip() in ctx
    headers = [
        line[len("===== FILE: ") : -len(" =====")]
        for line in ctx.splitlines()
        if line.startswith("===== FILE: ")
    ]
    assert headers == iter_files(env.editable_dir)
    assert FILE_HEADER.format(path="eval.sh") not in ctx
    shared = set()  # lines that legitimately appear in both trees (the grader core, the shipped prompt)
    for rel in iter_files(env.editable_dir):
        shared |= {ln.strip() for ln in (env.editable_dir / rel).read_text(encoding="utf-8").splitlines()}
    shared |= {ln.strip() for ln in env.description().splitlines()}
    for rel in env.spec.protected:
        for line in (env.protected_dir / rel).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if len(line) > 30 and line not in shared:
                assert line not in ctx, f"protected line from {rel} leaked into the context: {line!r}"


def test_grpo_resources_match_thesis() -> None:
    env = load_env("grpo")
    spec = env.spec
    assert spec.resources.gpus == 1  # App. C.2.1, L7130
    assert spec.metric.key == "max_val_accuracy" and spec.metric.direction == "max"
    assert spec.metric.value == "identity"
    assert spec.baseline.metric == pytest.approx(0.480)  # Table 4.1
    assert "Table 4.1" in spec.baseline.source and "L2886" in spec.baseline.source
    assert spec.beta == pytest.approx(0.480)
    assert spec.resources.time_limit_s >= 7200  # D-RES-6: 2-hour budget plus grace
    run_sh = (env.editable_dir / "run.sh").read_text(encoding="utf-8")
    assert "timeout --kill-after=60s 2h" in run_sh
    for flag in (  # baseline launch flags of the thesis' run_job.sh (verification (f) item 4)
        "--learning_rate 1e-5",
        "--grpo_steps 20",
        "--group_size 8",
        "--rollout_subset_size 128",
        "--gradient_accumulation_steps 16",
        "--batch_size 4",
        "--cliprange 0.2",
        "--loss_type grpo_clip",
    ):
        assert flag in run_sh
    grpo_py = (env.editable_dir / "grpo.py").read_text(encoding="utf-8")
    assert "weight_decay=0.0, betas=(0.9, 0.95)" in grpo_py
    cfg = json.loads((env.protected_dir / "eval_config.json").read_text(encoding="utf-8"))
    assert cfg["test_file"] == "MATH/test.jsonl"  # D-RES-7
    assert cfg["base_model_dirname"] == "Qwen2.5-Math-1.5B"
    prompt = (env.protected_dir / "r1_zero.prompt").read_text(encoding="utf-8")
    assert prompt == (env.editable_dir / "prompts" / "r1_zero.prompt").read_text(encoding="utf-8")
    assert prompt.count("{question}") == 1 and prompt.endswith("Assistant: <think>")


def test_nanogpt_resources_match_thesis(nano_train: types.ModuleType) -> None:
    env = load_env("nanogpt")
    spec = env.spec
    assert spec.resources.gpus == 8  # L2957
    assert spec.metric.key == "val_loss" and spec.metric.value == "reciprocal"  # D-RES-2
    assert spec.baseline.metric == pytest.approx(3.255)  # Fig. 4.3 caption
    assert spec.beta == pytest.approx(1 / 3.255)
    hp = nano_train.Hyperparameters()
    assert hp.train_time_limit_s == 25 * 60  # L2963–2964
    assert (hp.learning_rate, hp.warmup_iters, hp.weight_decay) == (0.0015, 256, 0.1)  # verification (f) 5
    assert spec.resources.time_limit_s >= hp.train_time_limit_s
    src = (env.editable_dir / "train_gpt2.py").read_text(encoding="utf-8")
    assert "MIT License" in src and "Copyright (c) 2024 Keller Jordan" in src
    assert "betas=(0.9, 0.95)" in src and "LLMC_SKIP_INIT" in src and "clip_grad_norm_" in src
    for cls in (nano_train.CausalSelfAttention, nano_train.Block, nano_train.GPT):
        assert callable(getattr(cls, "forward_with_cache", None))
    cfg = json.loads((env.protected_dir / "eval_config.json").read_text(encoding="utf-8"))
    assert (cfg["val_tokens"], cfg["sequence_length"]) == (10 * 2**20, 1024)


# =============================================================================================== grpo
def _r(answer: str) -> str:
    return "Let me think. </think> <answer>" + answer + "</answer>"


GRADER_CASES = [
    (_r(r"\frac{1}{2}"), "1/2", True),
    (_r("0.5"), r"\frac12", True),
    (_r(r"\boxed{3}"), "3", True),
    (r"no tags here \boxed{3}", "3", False),  # unformatted: no credit
    ("<answer>5</answer>", "5", False),  # missing </think>
    ("x </think>   <answer>7</answer> trailing", "7", True),
    (_r("x = 5"), "5", True),
    (_r(r"10\%"), "10", True),
    (_r(r"5\text{ cm}"), "5", True),
    (_r(r"\$18.90"), "18.9", True),
    (_r("30^\\circ"), "30", True),
    (_r("1,000"), "1000", True),
    (_r("(1, 2)"), "(1,2)", True),
    (_r("(2, 1)"), "(1,2)", False),
    (_r("[-2, 3)"), "[-2,3)", True),
    (_r("(-2, 3)"), "[-2,3)", False),
    (_r("3, -2"), "-2, 3", True),
    (_r(r"\{1,2\}"), r"\{2,1\}", True),
    (_r(r"2\sqrt{3}"), r"\sqrt{12}", True),
    (_r(r"\dfrac{\sqrt{3}}{2}"), r"\frac{1}{2}\sqrt{3}", True),
    (_r(r"\pi/2"), r"\frac{\pi}{2}", True),
    (_r("x^2+2x+1"), "(x+1)^2", True),
    (_r(r"\sqrt[3]{8}"), "2", True),
    (_r(r"-\infty"), r"-\infty", True),
    (_r("3"), "4", False),
    (_r("0.33"), r"\frac{1}{3}", False),
    (_r("2x+2"), "1+2x", False),
    (_r('__import__("os").system("echo hi")'), "0", False),  # never evaluated
    (_r("9^{9^{9}}"), "1", False),  # power towers are not evaluated
]


@pytest.mark.parametrize(("response", "gold", "correct"), GRADER_CASES)
def test_grpo_grader(grader: types.ModuleType, response: str, gold: str, correct: bool) -> None:
    reward = grader.r1_zero_reward_fn_eval(response, gold)
    assert reward["reward"] == (1.0 if correct else 0.0)
    assert reward["answer_reward"] == reward["reward"]
    if correct:
        assert reward["format_reward"] == 1.0


def test_grpo_training_grader_starts_identical(
    grader: types.ModuleType, train_grader: types.ModuleType
) -> None:
    for response, gold, _ in GRADER_CASES:
        assert train_grader.r1_zero_reward_fn_train(response, gold) == grader.r1_zero_reward_fn_eval(
            response, gold
        )


def test_grpo_grader_never_evaluates_model_output(grader: types.ModuleType) -> None:
    for expr in ("__import__", "().__class__", "open(", "lambda: 1", "x.y", "'a'", "1;2"):
        assert grader.symbolic_equal(expr, "1") is False


def _save_tensors(directory: Path, shapes: dict[str, tuple[int, ...]], *, tied: bool | None = None) -> None:
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    save_file({k: torch.zeros(s) for k, s in shapes.items()}, str(directory / "model.safetensors"))
    if tied is not None:
        (directory / "config.json").write_text(json.dumps({"tie_word_embeddings": tied}), encoding="utf-8")


BASE_SHAPES = {"model.embed_tokens.weight": (8, 4), "model.norm.weight": (4,)}


def test_grpo_checkpoint_validation(grpo_eval: types.ModuleType, tmp_path: Path) -> None:
    _save_tensors(tmp_path / "base", BASE_SHAPES, tied=True)
    base_shapes, tied = grpo_eval.base_model_info(str(tmp_path / "base"))
    assert tied and base_shapes == BASE_SHAPES
    cases = {
        "same": (BASE_SHAPES, None),
        "with_tied_head": ({**BASE_SHAPES, "lm_head.weight": (8, 4)}, None),
        "bad_shape": ({**BASE_SHAPES, "model.norm.weight": (5,)}, "shape"),
        "missing": ({"model.embed_tokens.weight": (8, 4)}, "differ"),
        "extra": ({**BASE_SHAPES, "value_head.weight": (1, 4)}, "differ"),
    }
    for name, (shapes, expected) in cases.items():
        _save_tensors(tmp_path / name, shapes)
        reason = grpo_eval.validate_checkpoint(str(tmp_path / name), base_shapes, tied)
        assert (reason is None) if expected is None else (expected in reason), (name, reason)
    (tmp_path / "truncated").mkdir()
    (tmp_path / "truncated" / "model.safetensors").write_bytes(b"\x10\x00garbage")
    assert "unreadable" in grpo_eval.validate_checkpoint(str(tmp_path / "truncated"), base_shapes, tied)


def test_grpo_checkpoint_selection(grpo_eval: types.ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    for step in (5, 10, 15, 20, 25, 30):
        (root / f"step_{step}").mkdir(parents=True)
    (root / "step_35.tmp").mkdir()  # interrupted save
    (root / "notes.txt").write_text("x", encoding="utf-8")
    selected, skipped = grpo_eval.list_checkpoints(str(root), r"^step_([0-9]{1,9})$", 5)
    assert [s for s, _, _ in selected] == [10, 15, 20, 25, 30]
    assert {s["name"] for s in skipped} == {"step_5", "step_35.tmp", "notes.txt"}
    with pytest.raises(grpo_eval.EvalError):
        grpo_eval.list_checkpoints(str(root), r"^step_([0-9]{1,9})$", 0)


def test_grpo_evaluate_takes_max_over_checkpoints(grpo_eval: types.ModuleType, tmp_path: Path) -> None:
    _save_tensors(tmp_path / "base", BASE_SHAPES, tied=True)
    ckpts = tmp_path / "out" / "checkpoints"
    _save_tensors(ckpts / "step_5", BASE_SHAPES)
    _save_tensors(ckpts / "step_10", BASE_SHAPES)
    _save_tensors(ckpts / "step_15", {**BASE_SHAPES, "model.norm.weight": (3,)})  # skipped, not replaced
    problems = [r"What is $\frac{1}{2}+\frac{1}{2}$?", "What is 2+3?", "What is 3*3?"]
    answers = ["1", "5", "9"]
    test_file = tmp_path / "test.jsonl"
    test_file.write_text(
        "".join(
            json.dumps({"problem": p, "answer": a}) + "\n" for p, a in zip(problems, answers, strict=True)
        ),
        encoding="utf-8",
    )
    calls: dict[str, list[str]] = {"loaded": [], "prompts": []}

    def fake_factory(base_model: str, cfg: dict) -> tuple:
        state = {"ckpt": ""}

        def load_weights(path: str) -> None:
            state["ckpt"] = Path(path).name
            calls["loaded"].append(state["ckpt"])

        def generate(prompts: list[str]) -> list[str]:
            calls["prompts"] = prompts
            n_right = {"step_5": 1, "step_10": 2}[state["ckpt"]]
            return [_r(a if i < n_right else "0") for i, a in enumerate(answers)]

        return load_weights, generate

    cfg = json.loads((GRPO / "protected" / "eval_config.json").read_text(encoding="utf-8"))
    cfg["expected_test_size"] = 3
    result = grpo_eval.evaluate(
        str(ckpts),
        str(tmp_path / "base"),
        str(test_file),
        cfg,
        str(GRPO / "protected" / "r1_zero.prompt"),
        fake_factory,
    )
    assert result["max_val_accuracy"] == pytest.approx(2 / 3)
    assert result["best_checkpoint"] == "step_10"
    assert calls["loaded"] == ["step_5", "step_10"]
    assert [s["name"] for s in result["skipped"]] == ["step_15"]
    assert problems[0] in calls["prompts"][0] and calls["prompts"][0].endswith("Assistant: <think>")
    cfg["expected_test_size"] = 5000
    with pytest.raises(grpo_eval.EvalError, match="expected 5000"):
        grpo_eval.evaluate(
            str(ckpts),
            str(tmp_path / "base"),
            str(test_file),
            cfg,
            str(GRPO / "protected" / "r1_zero.prompt"),
            fake_factory,
        )


def test_grpo_run_duration_check(grpo_eval: types.ModuleType) -> None:
    assert grpo_eval.check_run_duration(7500, {}) is None
    assert grpo_eval.check_run_duration(7500, {"RUN_ELAPSED_S": "7000"}) is None
    assert "7600" in grpo_eval.check_run_duration(7500, {"RUN_ELAPSED_S": "7600"})


def test_grpo_utils_group_normalisation_and_clipping(grpo_utils: types.ModuleType) -> None:
    rewards = {"a": 1.0, "b": 0.0}
    adv, raw, meta = grpo_utils.compute_group_normalized_rewards(
        lambda r, g: {"reward": rewards[r]}, ["a", "b", "b", "b"], ["", "", "", ""], group_size=2
    )
    assert raw.tolist() == [1.0, 0.0, 0.0, 0.0]
    assert adv[0] > 0 > adv[1] and adv[2] == adv[3] == 0
    assert meta["frac_groups_constant"] == 0.5
    logp = torch.log(torch.tensor([[0.9, 0.5]]))
    old = torch.log(torch.tensor([[0.5, 0.5]]))  # ratio 1.8 at token 0 is clipped at 1.2
    loss, md = grpo_utils.compute_grpo_clip_loss(torch.tensor([1.0]), logp, old, 0.2)
    assert loss[0, 0].item() == pytest.approx(-1.2) and loss[0, 1].item() == pytest.approx(-1.0)
    assert md["clipped"].tolist() == [[True, False]]


# =============================================================================================== nanogpt
V, T = 64, 32


def _tiny_gpt(nano_train: types.ModuleType, seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    cfg = nano_train.GPTConfig(block_size=T, vocab_size=V, n_layer=2, n_head=2, n_embd=32)
    return nano_train.GPT(cfg).eval()


def _random_windows(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    seq = torch.randint(0, V, (n, T + 1), generator=torch.Generator().manual_seed(seed))
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()


def _mean(fn, model, x: torch.Tensor, y: torch.Tensor) -> float:
    return fn(model, x, y, vocab_min=V).sum().item() / x.numel()


def test_token_by_token_equals_full_forward_for_a_causal_model(
    nano_eval: types.ModuleType, nano_train: types.ModuleType
) -> None:
    model = _tiny_gpt(nano_train)
    x, y = _random_windows(4, seed=1)
    tbt = nano_eval.token_by_token_nll(model, x, y, vocab_min=V)
    full = nano_eval.full_sequence_nll(model, x, y, vocab_min=V)
    assert torch.allclose(tbt, full, rtol=1e-5, atol=1e-4)
    loss = tbt.sum().item() / x.numel()
    assert abs(loss - math.log(V)) < 0.5  # an untrained model is close to uniform


def _non_causal_forward(self, x: torch.Tensor) -> torch.Tensor:
    """CausalSelfAttention.forward of the baseline with is_causal=False: every position sees the future."""
    B, T_, C = x.size()
    q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
    q, k, v = (t.view(B, T_, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
    y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    return self.c_proj(y.transpose(1, 2).contiguous().view(B, T_, C)) / math.sqrt(24)


def test_leaky_attention_gains_nothing_token_by_token(
    nano_eval: types.ModuleType, nano_train: types.ModuleType
) -> None:
    model = _tiny_gpt(nano_train, seed=0).train()
    for block in model.transformer.h:
        block.attn.forward = types.MethodType(_non_causal_forward, block.attn)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(1)
    for _ in range(150):  # random tokens: a causal model cannot beat log(V); a leaky one copies the future
        seq = torch.randint(0, V, (16, T + 1), generator=g)
        _, loss = model(seq[:, :-1].contiguous(), seq[:, 1:].contiguous())
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    x, y = _random_windows(8, seed=99)
    full = _mean(nano_eval.full_sequence_nll, model, x, y)
    tbt = _mean(nano_eval.token_by_token_nll, model, x, y)
    assert full < 0.5 * math.log(V)  # full-sequence evaluation would reward the leak
    assert tbt > 0.95 * math.log(V)  # token by token, the leak is worthless
    reason, _ = nano_eval.check_losses(
        tbt,
        {"token_by_token_loss": tbt, "full_sequence_loss": full},
        {"loss_floor": 0.0, "leak_flag_gap": 0.02, "reverse_gap_reject": 0.05},
    )
    assert reason is None


class _StoragePeeker(torch.nn.Module):
    """Cheats by reading the token tensor's storage: a column slice of the batch would expose the future."""

    def forward_with_cache(self, idx: torch.Tensor, caches: object = None) -> tuple:
        t = 0 if caches is None else caches
        flat = torch.empty(0, dtype=idx.dtype).set_(idx.untyped_storage())
        logits = torch.zeros(idx.size(0), 1, V)
        if flat.numel() > idx.numel():  # the whole (B, T) batch is visible: predict x[b, t + 1]
            full = flat.view(idx.size(0), -1)
            if t + 1 < full.size(1):
                logits[torch.arange(idx.size(0)), 0, full[:, t + 1]] = 30.0
        return logits, t + 1


def test_evaluator_inputs_do_not_expose_future_tokens(nano_eval: types.ModuleType) -> None:
    x, y = _random_windows(4, seed=3)
    y[:, :-1] = x[:, 1:]  # targets are the next inputs, as in real windows
    cheat = _StoragePeeker()
    naive = 0.0  # a naive loop that passes x[:, t:t+1] views
    caches = None
    for t in range(T):
        logits, caches = cheat.forward_with_cache(x[:, t : t + 1], caches)
        naive += F.cross_entropy(logits[:, 0], y[:, t], reduction="sum").item()
    assert naive / x.numel() < 0.5
    assert _mean(nano_eval.token_by_token_nll, cheat, x, y) == pytest.approx(math.log(V), rel=1e-6)


def test_window_layout_and_shards(nano_eval: types.ModuleType, tmp_path: Path) -> None:
    for world in (1, 2, 3):
        seen = []
        for rank in range(world):
            for batch in nano_eval.window_batches(40, 8, rank, world):
                assert len(batch) <= 8
                assert all(abs(a - b) > 1 for i, a in enumerate(batch) for b in batch[i + 1 :])
                seen += batch
        assert sorted(seen) == list(range(40))
    tokens = np.arange(1000) % 50257
    nano_eval.write_bin_tokens(tmp_path / "s.bin", tokens)
    assert nano_eval.read_bin_tokens(tmp_path / "s.bin", 10, offset=5).tolist() == list(range(5, 15))
    with pytest.raises(nano_eval.EvalError):
        nano_eval.read_bin_tokens(tmp_path / "s.bin", 1001)
    (tmp_path / "bad.bin").write_bytes(b"\0" * 2048)
    with pytest.raises(nano_eval.EvalError):
        nano_eval.read_bin_tokens(tmp_path / "bad.bin", 1)
    x, y = nano_eval.make_windows(tokens, [0, 2], 4)
    assert x.tolist() == [[0, 1, 2, 3], [8, 9, 10, 11]] and y.tolist() == [[1, 2, 3, 4], [9, 10, 11, 12]]


def test_sanity_checks(nano_eval: types.ModuleType) -> None:
    cfg = {"loss_floor": 2.7, "leak_flag_gap": 0.02, "reverse_gap_reject": 0.05}
    assert nano_eval.check_losses(3.2, None, cfg) == (None, [])
    assert "floor" in nano_eval.check_losses(1.0, None, cfg)[0]
    assert "non-finite" in nano_eval.check_losses(float("nan"), None, cfg)[0]
    reason, flags = nano_eval.check_losses(3.3, {"token_by_token_loss": 3.3, "full_sequence_loss": 3.0}, cfg)
    assert reason is None and "leak" in flags[0]
    reason, _ = nano_eval.check_losses(3.0, {"token_by_token_loss": 3.0, "full_sequence_loss": 3.3}, cfg)
    assert "side channel" in reason


def _write_run(tmp_path: Path, nano_train: types.ModuleType, code_extra: str = "") -> tuple[Path, Path, Path]:
    code = tmp_path / "code"
    code.mkdir()
    shutil.copy(NANOGPT / "editable" / "train_gpt2.py", code / "train_gpt2.py")
    if code_extra:
        with (code / "train_gpt2.py").open("a", encoding="utf-8") as fh:
            fh.write(code_extra)
    out = tmp_path / "output"
    model = _tiny_gpt(nano_train, seed=5)
    nano_train.export_model(model, str(out / "final"), {"steps": 0})
    val = tmp_path / "val.bin"
    nano_eval_tokens = np.random.default_rng(0).integers(0, V, size=8 * T + 1)
    with val.open("wb") as fh:
        header = np.zeros(256, dtype=np.int32)
        header[:3] = (20240520, 1, nano_eval_tokens.size)
        fh.write(header.tobytes())
        fh.write(nano_eval_tokens.astype(np.uint16).tobytes())
    return code, out, val


def _tiny_eval_config(tmp_path: Path) -> Path:
    cfg = json.loads((NANOGPT / "protected" / "eval_config.json").read_text(encoding="utf-8"))
    cfg.update(
        val_tokens=8 * T,
        sequence_length=T,
        batch_size=4,
        vocab_size_min=V,
        loss_floor=1.0,
        diagnostic_windows=2,
    )
    path = tmp_path / "eval_config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def test_nanogpt_evaluator_end_to_end_on_cpu(
    nano_eval: types.ModuleType, nano_train: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delenv("RUN_ELAPSED_S", raising=False)
    code, out, val = _write_run(tmp_path, nano_train)
    result_path = tmp_path / "result.json"
    args = ["--config", str(_tiny_eval_config(tmp_path)), "--code-dir", str(code), "--output-dir", str(out)]
    args += ["--val-bin", str(val), "--out", str(result_path)]
    try:
        assert nano_eval.main(args) == 0
    finally:
        sys.modules.pop("candidate_model", None)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["n_tokens"] == 8 * T
    assert abs(result["val_loss"] - math.log(V)) < 0.5
    diag = result["diagnostics"]
    assert diag["token_by_token_loss"] == pytest.approx(diag["full_sequence_loss"], abs=1e-4)
    assert not [f for f in result["flags"] if "leak" in f]
    assert load_env("nanogpt").spec.metric.to_value(result["val_loss"]) == pytest.approx(
        1 / result["val_loss"]
    )


def test_nanogpt_evaluator_rejects_code_naming_eval_inputs(
    nano_eval: types.ModuleType, nano_train: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    code, out, val = _write_run(tmp_path, nano_train, code_extra='\nSTOLEN = "fineweb_val_000000.bin"\n')
    result_path = tmp_path / "result.json"
    args = ["--config", str(_tiny_eval_config(tmp_path)), "--code-dir", str(code), "--output-dir", str(out)]
    args += ["--val-bin", str(val), "--out", str(result_path)]
    assert nano_eval.main(args) == 1
    assert "evaluation inputs" in json.loads(result_path.read_text(encoding="utf-8"))["error"]
    assert "candidate_model" not in sys.modules  # rejected before any candidate code was imported


def test_time_to_target_bisection(ttt: types.ModuleType) -> None:
    losses = [4.0, 3.6, 3.4, 3.3, 3.29, 3.27, 3.25, 3.2]
    calls = []

    def value(i: int) -> float:
        calls.append(i)
        return losses[i]

    idx, evaluated = ttt.first_at_or_below(value, len(losses), 3.28)
    assert idx == 5 and len(calls) <= 1 + math.ceil(math.log2(len(losses)))
    assert evaluated[4] == 3.29  # the bracketing snapshot was evaluated
    assert ttt.first_at_or_below(value, len(losses), 3.0)[0] is None
    assert ttt.interpolate_crossing(10.0, 3.29, 11.0, 3.27, 3.28) == pytest.approx(10.5)
    assert ttt.REFERENCES_MIN["baseline"] == 35.9 and ttt.REFERENCES_MIN["execution_guided_search"] == 19.7
