"""Trainer behaviour on tiny CPU models (Phase 1 acceptance: the loss goes down)."""

from pathlib import Path

import pytest
import torch

from csia.core.data import PackedDataset, pack_documents
from csia.core.models import ModelConfig, build_causal_lm
from csia.core.train import (
    IGNORE_INDEX,
    PackedBlockSource,
    SequenceListSource,
    TrainConfig,
    Trainer,
    build_sft_example,
)

MODEL = ModelConfig(arch="gpt2", d_model=64, n_layers=2, n_heads=4, max_seq_len=64)


def _packed(tmp_path: Path, tokenizer, texts: list[str], name: str) -> PackedBlockSource:  # type: ignore[no-untyped-def]
    pack_documents(
        (tokenizer(t)["input_ids"] for t in texts),
        tmp_path / name,
        vocab_size=len(tokenizer),
        eos_id=tokenizer.eos_token_id,
    )
    return PackedBlockSource(name, PackedDataset(tmp_path / name), 32)


def _model(tokenizer, seed: int = 0):  # type: ignore[no-untyped-def]
    cfg = MODEL.model_copy(update={"vocab_size": len(tokenizer), "init_seed": seed})
    return build_causal_lm(cfg, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)


def _cfg(**kw: object) -> TrainConfig:
    base: dict[str, object] = {
        "seq_len": 32,
        "batch_size": 8,
        "micro_batch_size": 4,
        "budget": {"kind": "steps", "value": 40},
        "optim": {"lr": 3e-3, "weight_decay": 0.0},
        "schedule": {"kind": "cosine", "warmup_ratio": 0.05},
    }
    base.update(kw)
    return TrainConfig.model_validate(base)


def test_loss_decreases_and_final_model_is_saved(tmp_path: Path, tiny_tokenizer, tiny_corpus) -> None:  # type: ignore[no-untyped-def]
    src = _packed(tmp_path, tiny_tokenizer, tiny_corpus, "a")
    result = Trainer(
        _model(tiny_tokenizer), _cfg(), {"a": src}, tmp_path / "run", tokenizer=tiny_tokenizer
    ).train()
    first = sum(loss for _, loss in result.losses[:3]) / 3
    last = sum(loss for _, loss in result.losses[-3:]) / 3
    assert last < 0.6 * first
    assert result.tokens_seen == 40 * 8 * 32 and result.tokens_by_source == {"a": 40 * 8 * 32}
    assert result.final_dir is not None and (Path(result.final_dir) / "config.json").exists()


def test_resume_is_exact(tmp_path: Path, tiny_tokenizer, tiny_corpus) -> None:  # type: ignore[no-untyped-def]
    src = _packed(tmp_path, tiny_tokenizer, tiny_corpus, "a")
    cfg = _cfg(budget={"kind": "steps", "value": 12})
    full = Trainer(_model(tiny_tokenizer), cfg, {"a": src}, tmp_path / "full").train()

    interrupted = Trainer(_model(tiny_tokenizer), cfg, {"a": src}, tmp_path / "split")
    part = interrupted.train(stop_at_step=5)
    assert part.interrupted and part.final_dir is None
    resumed = Trainer(_model(tiny_tokenizer, seed=99), cfg, {"a": src}, tmp_path / "split").train(resume=True)
    assert resumed.losses[0][0] == 5
    assert resumed.tokens_seen == full.tokens_seen
    torch.testing.assert_close(
        [loss for _, loss in resumed.losses], [loss for _, loss in full.losses[5:]], rtol=1e-4, atol=1e-5
    )


def test_masked_positions_do_not_train(tmp_path: Path, tiny_tokenizer) -> None:  # type: ignore[no-untyped-def]
    """With every label masked except the response, the loss only reflects response tokens."""
    prompt = tiny_tokenizer("question: what does the cat see?")["input_ids"]
    response = tiny_tokenizer(" answer: a red ball.")["input_ids"] + [tiny_tokenizer.eos_token_id]
    ids, labels = build_sft_example(prompt, response)
    assert labels[: len(prompt)] == [IGNORE_INDEX] * len(prompt)
    seq_len = 48
    assert len(ids) < seq_len  # no truncation: the whole response is supervised
    src = SequenceListSource("sft", [(ids, labels)] * 16, seq_len=seq_len, pad_id=tiny_tokenizer.pad_token_id)
    cfg = _cfg(
        seq_len=seq_len, budget={"kind": "steps", "value": 30}, optim={"lr": 1e-2, "weight_decay": 0.0}
    )
    model = _model(tiny_tokenizer)
    result = Trainer(model, cfg, {"sft": src}, tmp_path / "sft").train()
    assert result.losses[-1][1] < 0.3  # memorises the single response
    # the padding is not counted as seen tokens
    assert result.tokens_seen == 30 * 8 * len(ids)


@pytest.mark.slow
def test_replay_mixture_accounting(tmp_path: Path, tiny_tokenizer, tiny_corpus) -> None:  # type: ignore[no-untyped-def]
    a = _packed(tmp_path, tiny_tokenizer, tiny_corpus[:60], "a")
    b = _packed(tmp_path, tiny_tokenizer, tiny_corpus[60:], "b")
    cfg = _cfg(mixture={"a": 0.9, "b": 0.1}, budget={"kind": "epochs", "value": 1, "source": "a"})
    trainer = Trainer(_model(tiny_tokenizer), cfg, {"a": a, "b": b}, tmp_path / "mix")
    result = trainer.train()
    assert result.tokens_by_source["a"] >= len(a) * 32
    assert result.tokens_by_source["a"] + result.tokens_by_source["b"] == result.tokens_seen
