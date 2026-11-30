"""csia.core.embed: hashing embedder, transformers embedder on a tiny local model, config, vLLM guard."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from csia.core.embed import (
    QWEN3_EMBEDDING_0_6B,
    QWEN3_EMBEDDING_DIM,
    Embedder,
    EmbedderConfig,
    HashEmbedder,
    TransformersEmbedder,
    VLLMEmbedder,
    build_embedder,
    detailed_instruct,
    l2_normalize,
)

TEXTS = [
    "the river delta floods every spring and the farmers move their cattle",
    "a short one",
    "quantum error correction protects logical qubits from decoherence noise",
    "the river delta floods each spring; farmers move cattle to higher ground",
    "",
]


def test_l2_normalize_rows_and_zero_rows() -> None:
    x = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert x.dtype == np.float32
    np.testing.assert_allclose(x, [[0.6, 0.8], [0.0, 0.0]], atol=1e-6)
    with pytest.raises(ValueError):
        l2_normalize(np.zeros(3))


def test_hash_embedder_deterministic_unit_norm_and_lexical() -> None:
    emb = HashEmbedder(dim=128, seed=3)
    assert isinstance(emb, Embedder) and emb.dim == 128 and "d128" in emb.name
    a = emb.embed(TEXTS)
    b = HashEmbedder(dim=128, seed=3).embed(TEXTS)
    assert a.shape == (len(TEXTS), 128) and a.dtype == np.float32
    np.testing.assert_array_equal(a, b)  # same across instances (no salted hash())
    norms = np.linalg.norm(a, axis=1)
    np.testing.assert_allclose(norms[:-1], 1.0, atol=1e-5)
    assert norms[-1] == 0.0  # empty text has no features
    sims = a @ a.T
    assert sims[0, 3] > 0.5 > sims[0, 2]  # shared vocabulary -> high inner product
    assert not np.array_equal(a, HashEmbedder(dim=128, seed=4).embed(TEXTS))
    assert emb.embed([]).shape == (0, 128)


def test_hash_embedder_sublinear_tf() -> None:
    emb = HashEmbedder(dim=64)
    once, many = emb.embed(["alpha beta", "alpha alpha alpha alpha beta"])
    # with raw tf the repeated word would dominate; 1 + log(tf) keeps beta's weight visible
    assert float(once @ many) > 0.85


def test_config_defaults_and_build() -> None:
    cfg = EmbedderConfig()
    assert cfg.kind == "transformers" and cfg.model == QWEN3_EMBEDDING_0_6B and QWEN3_EMBEDDING_DIM == 1024
    assert cfg.pooling == "last_token" and cfg.instruction is None
    with pytest.raises(ValidationError):
        EmbedderConfig(unknown=1)  # type: ignore[call-arg]
    emb = build_embedder(EmbedderConfig(kind="hash", dim=32, seed=1))
    assert isinstance(emb, HashEmbedder) and emb.dim == 32


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from csia.core.models import ModelConfig, build_causal_lm, save_tokenizer, train_bpe_tokenizer

    corpus = [t for t in TEXTS if t] * 20 + ["more words about rivers, qubits, cattle and spring floods"] * 20
    tok = train_bpe_tokenizer(corpus, vocab_size=300)
    model = build_causal_lm(
        ModelConfig(arch="llama", vocab_size=len(tok), d_model=32, n_layers=2, n_heads=2, max_seq_len=256),
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    out = tmp_path_factory.mktemp("tiny_embedder")
    model.save_pretrained(out)
    save_tokenizer(tok, out)
    return out


def test_transformers_embedder_last_token_matches_manual_eos_state(tiny_model_dir: Path) -> None:
    from transformers import AutoModel, AutoTokenizer

    emb = TransformersEmbedder(str(tiny_model_dir), max_length=256, batch_size=2)
    assert emb.dim == 32 and emb.append_eos  # the local BPE does not add EOS by itself
    out = emb.embed(TEXTS)
    assert out.shape == (len(TEXTS), 32) and out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)

    # Reference: one unpadded sequence ending in EOS; embedding = normalised last-layer state at EOS.
    tok = AutoTokenizer.from_pretrained(str(tiny_model_dir))
    base = AutoModel.from_pretrained(str(tiny_model_dir)).eval()
    ids = [*tok(TEXTS[2])["input_ids"], tok.eos_token_id]
    with torch.inference_mode():
        h = base(input_ids=torch.tensor([ids])).last_hidden_state[0, -1]
    ref = (h / h.norm()).numpy()
    np.testing.assert_allclose(out[2], ref, atol=1e-4)

    # Left padding + last-position pooling: a text embeds the same alone or in a padded batch.
    alone = emb.embed([TEXTS[1]])[0]
    np.testing.assert_allclose(out[1], alone, atol=1e-4)


def test_transformers_embedder_inputs_end_with_eos_and_truncate(tiny_model_dir: Path) -> None:
    emb = TransformersEmbedder(str(tiny_model_dir), max_length=8)
    batch = emb._prepare([TEXTS[0], "a"])
    ids, mask = batch["input_ids"], batch["attention_mask"]
    assert ids.shape[1] == 8  # truncated to max_length, EOS included
    eos = emb._tokenizer.eos_token_id
    assert ids[:, -1].tolist() == [eos, eos]  # left padding: every row ends with its EOS
    assert mask[1, 0].item() == 0  # the short text is padded on the left


def test_transformers_embedder_options(tiny_model_dir: Path) -> None:
    mean = TransformersEmbedder(str(tiny_model_dir), pooling="mean", append_eos=False, output_dim=16)
    out = mean.embed(TEXTS[:3])
    assert out.shape == (3, 16) and mean.dim == 16 and "mean" in mean.name
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(mean.embed([TEXTS[1]])[0], out[1], atol=1e-4)
    instr = TransformersEmbedder(str(tiny_model_dir), instruction="Retrieve related web documents")
    assert not np.allclose(
        instr.embed([TEXTS[0]]), TransformersEmbedder(str(tiny_model_dir)).embed([TEXTS[0]])
    )
    assert detailed_instruct("Do X", "q") == "Instruct: Do X\nQuery:q"
    with pytest.raises(ValueError):
        TransformersEmbedder(str(tiny_model_dir), output_dim=64)
    built = build_embedder(EmbedderConfig(model=str(tiny_model_dir), max_length=16))
    assert isinstance(built, TransformersEmbedder) and built.embed(["x"]).shape == (1, 32)


@pytest.mark.skipif(importlib.util.find_spec("vllm") is not None, reason="vLLM is installed")
def test_vllm_embedder_clear_error_without_vllm() -> None:
    with pytest.raises(ImportError, match="vLLM"):
        VLLMEmbedder("any-model")
