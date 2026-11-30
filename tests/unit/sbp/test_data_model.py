"""D_pretrain construction (§3.4.1) and the Qwen3-based architecture (Table B.9)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from csia.core.data import read_sharded_jsonl
from csia.core.models import train_bpe_tokenizer
from csia.sbp.data.clean import CleanConfig, clean_text
from csia.sbp.data.dclm import (
    CorpusConfig,
    SplitConfig,
    build_pool,
    iter_texts,
    select_documents,
    split_pool,
)
from csia.sbp.model.llama_qknorm import ArchConfig, build_model, count_parameters_analytically, hf_config


# --------------------------------------------------------------------------- cleaning
def test_clean_text_normalizes_newlines_urls_and_unicode() -> None:
    cfg = CleanConfig(max_url_chars=40)
    raw = "CafÃ© opening.\n\n\n\n\nSee https://a.io/x and https://b.io/" + "y" * 60 + " today.  \nEnd"
    out = clean_text(raw, cfg)
    assert out.startswith("Café opening.")  # mojibake repaired (ftfy)
    assert "\n\n\n" not in out
    assert "https://a.io/x" in out  # short URL kept
    assert "b.io" not in out  # long URL removed
    assert "today.\nEnd" in out  # trailing spaces before a newline removed


def test_build_pool_writes_dense_ids(tmp_path: Path) -> None:
    stats = build_pool(CorpusConfig(synthetic_docs=50, synthetic_topics=5), tmp_path / "pool", seed=1)
    recs = list(read_sharded_jsonl(tmp_path / "pool"))
    assert stats["kept"] == len(recs) == 50
    assert [r["id"] for r in recs] == list(range(50))
    assert not any("example.org/xxxx" in r["text"] for r in recs)  # long smoke URLs are cleaned


# --------------------------------------------------------------------------- split
def test_select_documents_subsets_and_filters() -> None:
    lengths = [10] * 200 + [5000] * 10  # the last 10 exceed the 4,096-token limit
    cfg = SplitConfig(d_pretrain_tokens=300, oracle_tokens=900, heldout_tokens=100)
    sel = select_documents(lengths, cfg, seed=0)
    pre, orc, held = set(sel.d_pretrain), set(sel.oracle), set(sel.heldout)
    assert sel.too_long == 10
    assert all(i < 200 for i in orc | held)
    assert pre <= orc  # D_pretrain ⊂ oracle (D-SBP-14)
    assert not held & orc
    assert sel.tokens == {"d_pretrain": 300, "oracle": 900, "heldout": 100}
    again = select_documents(lengths, cfg, seed=0)
    assert again.d_pretrain.tolist() == sel.d_pretrain.tolist()
    other = select_documents(lengths, cfg, seed=1)
    assert other.d_pretrain.tolist() != sel.d_pretrain.tolist()


def test_select_documents_fails_when_pool_too_small() -> None:
    with pytest.raises(ValueError, match="D_pretrain needs"):
        select_documents([10] * 5, SplitConfig(d_pretrain_tokens=100), seed=0)


def test_split_pool_end_to_end(tmp_path: Path) -> None:
    build_pool(CorpusConfig(synthetic_docs=120, synthetic_topics=6), tmp_path / "pool")
    tok = train_bpe_tokenizer(iter_texts(tmp_path / "pool"), vocab_size=400)
    out = {k: tmp_path / k for k in ("d_pretrain", "oracle", "heldout")}
    info = split_pool(
        tmp_path / "pool",
        tok,
        SplitConfig(d_pretrain_tokens=1500, oracle_tokens=4000, heldout_tokens=500),
        out,
        seed=3,
    )
    pre = list(read_sharded_jsonl(out["d_pretrain"]))
    orc = list(read_sharded_jsonl(out["oracle"]))
    assert [r["id"] for r in pre] == list(range(len(pre)))  # dense ids for the pairing module
    assert {r["pool_id"] for r in pre} <= {r["pool_id"] for r in orc}
    assert info["tokens"]["d_pretrain"] >= 1500 and info["tokens"]["oracle"] >= 4000


# --------------------------------------------------------------------------- architecture
def test_tiny_model_has_qk_norm_and_thesis_rope() -> None:
    cfg = ArchConfig(size="tiny", vocab_size=300, context=64)
    model = build_model(cfg)
    attn = model.model.layers[0].self_attn
    assert hasattr(attn, "q_norm") and hasattr(attn, "k_norm")  # QK-norm (§3.4.1)
    assert attn.q_norm.weight.shape[0] == 128 // 4  # RMSNorm over each head's dimension
    assert model.config.rope_parameters["rope_theta"] == 5e5
    assert model.config.tie_word_embeddings is False
    assert count_parameters_analytically(cfg) == sum(p.numel() for p in model.parameters())
    out = model(input_ids=torch.randint(0, 300, (2, 16)))
    assert out.logits.shape == (2, 16, 300)


@pytest.mark.parametrize(("size", "low", "high"), [("3b", 2.8e9, 3.0e9), ("6b", 6.8e9, 7.0e9)])
def test_paper_sizes_match_table_b9(size: str, low: float, high: float) -> None:
    cfg = ArchConfig(size=size)  # type: ignore[arg-type]
    hc = hf_config(cfg)
    assert hc.head_dim == 128 and hc.vocab_size == 49152 and hc.max_position_embeddings == 4096
    assert hc.num_key_value_heads == 8
    assert low < count_parameters_analytically(cfg) < high


def test_custom_size_needs_all_dimensions() -> None:
    with pytest.raises(ValueError, match="needs"):
        ArchConfig(size="custom", layers=2).resolved()
    with pytest.raises(ValueError, match="divide"):
        ArchConfig(size="tiny", heads=3).resolved()
