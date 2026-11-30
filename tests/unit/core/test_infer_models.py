from pathlib import Path

import pytest

from csia.core.infer import ForbidTokensProcessor, HFGenerator, SamplingParams, truncate_at_stop
from csia.core.models import ModelConfig, build_causal_lm, count_parameters, load_tokenizer, save_tokenizer


@pytest.fixture(scope="module")
def generator(tiny_tokenizer):  # type: ignore[no-untyped-def]
    model = build_causal_lm(
        ModelConfig(
            arch="gpt2", vocab_size=len(tiny_tokenizer), d_model=32, n_layers=1, n_heads=2, max_seq_len=128
        ),
        eos_token_id=tiny_tokenizer.eos_token_id,
        pad_token_id=tiny_tokenizer.pad_token_id,
    )
    return HFGenerator(model, tiny_tokenizer, batch_size=2)


def test_tokenizer_save_load_and_specials(tmp_path: Path, tiny_tokenizer) -> None:  # type: ignore[no-untyped-def]
    assert tiny_tokenizer.eos_token == "<|endoftext|>" and tiny_tokenizer.pad_token == "<|pad|>"
    sep = tiny_tokenizer.convert_tokens_to_ids("<sep>")
    ids = tiny_tokenizer("a <sep> b")["input_ids"]
    assert sep in ids
    save_tokenizer(tiny_tokenizer, tmp_path / "tok")
    again = load_tokenizer(tmp_path / "tok")
    assert again("a <sep> b")["input_ids"] == ids and again.decode(ids) == "a <sep> b"


def test_build_models_offline() -> None:
    gpt = build_causal_lm(ModelConfig(arch="gpt2", vocab_size=100, d_model=32, n_layers=1, n_heads=2))
    llama = build_causal_lm(
        ModelConfig(arch="llama", vocab_size=100, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2)
    )
    assert count_parameters(gpt) > 0 and count_parameters(llama) > 0
    assert llama.config.num_key_value_heads == 2


def test_llama_rope_theta_is_applied() -> None:
    """SBP uses RoPE θ = 5e5 (§3.4.1); transformers 5 stores it in ``rope_parameters``."""
    model = build_causal_lm(
        ModelConfig(arch="llama", vocab_size=100, d_model=64, n_layers=1, n_heads=4, rope_theta=5e5)
    )
    head_dim = 64 // 4
    inv_freq = model.model.rotary_emb.inv_freq
    assert float(inv_freq[1]) == pytest.approx(5e5 ** (-2 / head_dim), rel=1e-5)


def test_generate_shapes_and_lengths(generator: HFGenerator) -> None:
    out = generator.generate(
        ["The cat", "A dog sees"], SamplingParams(n=3, temperature=1.0, max_new_tokens=6, seed=1)
    )
    assert len(out) == 2 and all(len(s) == 3 for s in out)
    assert all(s.num_tokens <= 6 for samples in out for s in samples)


def test_greedy_and_seeded_sampling_are_deterministic(generator: HFGenerator) -> None:
    g = SamplingParams(temperature=0.0, max_new_tokens=8)
    assert generator.generate(["The model"], g) == generator.generate(["The model"], g)
    s = SamplingParams(n=2, temperature=1.0, max_new_tokens=8, seed=7)
    assert generator.generate(["The model"], s) == generator.generate(["The model"], s)


def test_forbid_tokens_processor(generator: HFGenerator, tiny_tokenizer) -> None:  # type: ignore[no-untyped-def]
    banned = list(range(len(tiny_tokenizer)))
    allowed = tiny_tokenizer("cat")["input_ids"][0]
    banned.remove(allowed)
    out = generator.generate(
        ["x"],
        SamplingParams(temperature=1.0, max_new_tokens=5, seed=0),
        logits_processors=[ForbidTokensProcessor(banned)],
    )[0][0]
    assert set(out.token_ids) <= {allowed}


def test_stop_strings(generator: HFGenerator, tiny_tokenizer) -> None:  # type: ignore[no-untyped-def]
    # force the model to emit only "a" tokens and stop at the second one
    a_id = tiny_tokenizer("a")["input_ids"][0]
    proc = ForbidTokensProcessor([i for i in range(len(tiny_tokenizer)) if i != a_id])
    out = generator.generate(
        ["x"], SamplingParams(temperature=0.0, max_new_tokens=20, stop=("aa",)), logits_processors=[proc]
    )[0][0]
    assert out.finish_reason == "stop" and out.stop_string == "aa" and "aa" not in out.text


def test_truncate_at_stop_picks_earliest() -> None:
    assert truncate_at_stop("abc END x STOP", ["STOP", "END"]) == ("abc ", "END")
    assert truncate_at_stop("plain", ["Z"]) == ("plain", None)
