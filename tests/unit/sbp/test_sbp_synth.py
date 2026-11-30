"""Synthesizer-tuning (Eq. 3.3), synthesis and the no-distillation checks (§3.2–3.3)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from csia.core.data import PackedDataset, pack_documents, read_sharded_jsonl
from csia.core.infer import Generator, Sample, SamplingParams
from csia.core.models import train_bpe_tokenizer
from csia.core.train import IGNORE_INDEX, TrainConfig
from csia.sbp.model.llama_qknorm import ArchConfig, build_model
from csia.sbp.synth.format import SEP, build_pair_example, prompt_ids
from csia.sbp.synth.generate import GenerateConfig, seed_order, synthesize
from csia.sbp.synth.provenance import DistillationError, check_config, require_provenance, write_provenance
from csia.sbp.synth.synthesizer_tune import PairSource, run_synth_tune


def _tiny_arch(vocab: int, context: int) -> ArchConfig:
    return ArchConfig(
        size="custom", layers=1, d_model=32, heads=2, kv_heads=1, d_ffn=64, vocab_size=vocab, context=context
    )


def test_pair_example_masks_d1_and_separator() -> None:
    ids, labels = build_pair_example([5, 6, 7], [8, 9], sep_id=1, eos_id=0)
    assert ids == [5, 6, 7, 1, 8, 9, 0]
    assert labels == [IGNORE_INDEX] * 4 + [8, 9, 0]  # loss only on d2 (and its EOS)
    ids, labels = build_pair_example([5] * 6, [8] * 6, sep_id=1, eos_id=0, context=9)
    assert len(ids) == 9 and labels[7:] == [8, 8]
    with pytest.raises(ValueError, match="separator"):
        build_pair_example([5, 1], [8], sep_id=1, eos_id=0)
    with pytest.raises(ValueError, match="no room"):
        build_pair_example([5] * 8, [8], sep_id=1, eos_id=0, context=9)
    assert prompt_ids([4, 5], sep_id=1) == [4, 5, 1]


@pytest.fixture
def sep_tokenizer(tiny_corpus: list[str]):  # type: ignore[no-untyped-def]
    return train_bpe_tokenizer(tiny_corpus, vocab_size=320, special_tokens=[SEP])


@pytest.fixture
def packed_docs(tmp_path: Path, sep_tokenizer, tiny_corpus: list[str]) -> PackedDataset:  # type: ignore[no-untyped-def]
    ids = [sep_tokenizer(t, add_special_tokens=False)["input_ids"][:30] for t in tiny_corpus[:12]]
    pack_documents(ids, tmp_path / "dpre", vocab_size=len(sep_tokenizer), eos_id=sep_tokenizer.eos_token_id)
    return PackedDataset(tmp_path / "dpre")


def test_pair_source_and_synth_tune(tmp_path: Path, sep_tokenizer, packed_docs: PackedDataset) -> None:  # type: ignore[no-untyped-def]
    sep = sep_tokenizer.convert_tokens_to_ids(SEP)
    pairs = np.array([[0, 1], [0, 2], [3, 4], [5, 6]], dtype=np.int64)  # d1=0 has two d2 (§3.3.2)
    src = PairSource(
        "pairs",
        packed_docs,
        pairs,
        sep_id=sep,
        eos_id=sep_tokenizer.eos_token_id,
        pad_id=sep_tokenizer.pad_token_id,
        seq_len=80,
    )
    ex = src.example(0)
    d1 = packed_docs.doc(0)[:-1]
    n1 = len(d1)
    assert ex["input_ids"][:n1].tolist() == d1.tolist() and ex["input_ids"][n1] == sep
    assert (ex["labels"][: n1 + 1] == IGNORE_INDEX).all()  # d1 and <sep> masked
    assert (ex["labels"][n1 + 1 : int(ex["attention_mask"].sum())] != IGNORE_INDEX).all()
    with pytest.raises(ValueError, match="empty"):
        PairSource("p", packed_docs, np.zeros((0, 2), dtype=np.int64), sep_id=sep, eos_id=0, pad_id=1)

    model = build_model(_tiny_arch(len(sep_tokenizer), 80))
    cfg = TrainConfig(
        seq_len=80,
        batch_size=2,
        micro_batch_size=2,
        budget={"kind": "epochs", "value": 1, "source": "pairs"},
        optim={"lr": 5e-6},
        schedule={"kind": "constant", "warmup_ratio": 0},
        snapshot_every=1,
    )
    result, snaps = run_synth_tune(model, sep_tokenizer, packed_docs, pairs, cfg, tmp_path / "st", sep_id=sep)
    assert result.steps == 2
    assert [p.name for p in snaps] == ["step-0000001", "final"]  # several checkpoints (Ap. B.1.1)


class ScriptedGenerator(Generator):
    """Returns canned continuations; records the prompts it saw."""

    def __init__(self, outputs: list[list[int]]) -> None:
        self.outputs = outputs
        self.k = 0
        self.prompts: list[list[int]] = []
        self.params: list[SamplingParams] = []

    def generate(self, prompts: Sequence[Any], params: SamplingParams, *, logits_processors: Any = None):  # type: ignore[no-untyped-def,override]
        res = []
        self.params.append(params)
        for p in prompts:
            self.prompts.append(list(p))
            ids = self.outputs[self.k % len(self.outputs)]
            self.k += 1
            res.append([Sample(" ".join(map(str, ids)), len(ids), "eos", None, tuple(ids))])
        return res


def test_synthesize_filters_repetition_and_samples_d1(tmp_path: Path, packed_docs: PackedDataset) -> None:
    good = list(range(100, 130))
    looping = list(range(200, 213)) * 3  # a 13-token shingle repeated → repetition failure
    gen = ScriptedGenerator([good, looping])
    cfg = GenerateConfig(batch_size=4, max_new_tokens=64)
    stats = synthesize(gen, packed_docs, cfg, tmp_path / "syn", sep_id=7, target_tokens=90, seed=0)
    recs = list(read_sharded_jsonl(tmp_path / "syn"))
    assert stats.rejected_repetition >= 1 and stats.kept == len(recs) == 3 and stats.tokens == 90
    assert all(r["num_tokens"] == 30 for r in recs)
    assert all(p[-1] == 7 for p in gen.prompts)  # prompt = d1 <sep>
    assert gen.params[0].temperature == 1.0 and gen.params[0].top_p == 0.9  # Ap. B.1.1
    first = next(seed_order(packed_docs.n_docs, 0))
    assert recs[0]["d1"] == first


def test_synthesize_gives_up_when_everything_fails(tmp_path: Path, packed_docs: PackedDataset) -> None:
    gen = ScriptedGenerator([list(range(13)) * 2])
    cfg = GenerateConfig(batch_size=2, max_attempts_factor=1.0)
    stats = synthesize(gen, packed_docs, cfg, tmp_path / "syn", sep_id=7, target_docs=4)
    assert stats.kept == 0 and stats.attempted == 4


def test_no_distillation_checks(tmp_path: Path) -> None:
    check_config({"synth_tune": {"init_from": "baseline"}, "generate": {"model": "synthesizer"}})
    with pytest.raises(DistillationError):
        check_config({"synthesize": {"generate": {"model": "meta-llama/Llama-3-70B"}}})
    with pytest.raises(DistillationError):
        check_config({"synth_tune": {"init_from": "Qwen/Qwen3-8B"}})
    with pytest.raises(DistillationError, match="no sbp_provenance"):
        require_provenance(tmp_path, roles=("baseline",), d_pretrain_hash="h")
    write_provenance(tmp_path, role="baseline", d_pretrain_hash="h")
    require_provenance(tmp_path, roles=("baseline",), d_pretrain_hash="h")
    with pytest.raises(DistillationError, match="different D_pretrain"):
        require_provenance(tmp_path, roles=("baseline",), d_pretrain_hash="other")
    with pytest.raises(DistillationError, match="role"):
        require_provenance(tmp_path, roles=("synthesizer",), d_pretrain_hash="h")
