"""CPT with replay, instruction tuning masks, lexical diversity, factuality audit and the scaling grid."""

import csv
from pathlib import Path

import numpy as np

from csia.core.data import PackedDataset, ShardedJsonlWriter
from csia.core.models import ModelConfig, build_causal_lm
from csia.core.train import IGNORE_INDEX, TrainConfig
from csia.entigraph.analysis import export_sample, ngram_overlap_percent, score_annotations
from csia.entigraph.config import EntiGraphRunConfig
from csia.entigraph.pipeline import _subsample
from csia.entigraph.scale import collect, scale_jobs
from csia.entigraph.train.cpt import pack_texts, run_cpt
from csia.entigraph.train.instruct import encode_conversation


def test_cpt_with_replay_coin(tmp_path: Path, tiny_tokenizer, tiny_corpus) -> None:  # type: ignore[no-untyped-def]
    pack_texts(tiny_corpus[:60], tiny_tokenizer, tmp_path / "syn")
    pack_texts(tiny_corpus[60:], tiny_tokenizer, tmp_path / "rep")
    cfg = TrainConfig.model_validate(
        {
            "seq_len": 32,
            "batch_size": 4,
            "micro_batch_size": 4,
            "mixing": "per_batch_coin",
            "mixture": {"synthetic": 0.9, "replay": 0.1},
            "budget": {"kind": "epochs", "value": 2, "source": "synthetic"},
            "optim": {"lr": 3e-3},
        }
    )
    model = build_causal_lm(
        ModelConfig(
            arch="llama", vocab_size=len(tiny_tokenizer), d_model=32, n_layers=1, n_heads=2, max_seq_len=64
        ),
        eos_token_id=tiny_tokenizer.eos_token_id,
    )
    res = run_cpt(model, tiny_tokenizer, tmp_path / "syn", tmp_path / "rep", cfg, tmp_path / "run")
    n_blocks = PackedDataset(tmp_path / "syn").num_blocks(32)
    assert res.tokens_by_source["synthetic"] >= 2 * n_blocks * 32  # two full epochs of the synthetic corpus
    assert res.tokens_by_source["replay"] > 0 and res.final_dir is not None


def test_pack_texts_respects_max_tokens(tmp_path: Path, tiny_tokenizer, tiny_corpus) -> None:  # type: ignore[no-untyped-def]
    stats = pack_texts(tiny_corpus, tiny_tokenizer, tmp_path / "p", max_tokens=200)
    assert 200 <= stats.n_tokens < 200 + 200


def test_instruct_masks_everything_but_assistant(tiny_tokenizer) -> None:  # type: ignore[no-untyped-def]
    conv = [
        {"role": "user", "content": "Tell me about a map."},
        {"role": "assistant", "content": "A map shows places."},
    ]
    ids, labels = encode_conversation(tiny_tokenizer, conv)
    supervised = [i for i, lab in zip(ids, labels, strict=True) if lab != IGNORE_INDEX]
    assert tiny_tokenizer.decode(supervised).startswith("A map shows places.")
    assert supervised[-1] == tiny_tokenizer.eos_token_id
    assert labels[0] == IGNORE_INDEX


def test_instruct_with_chat_template(tiny_tokenizer) -> None:  # type: ignore[no-untyped-def]
    tok = tiny_tokenizer.__class__.from_pretrained  # noqa: F841 - keep fixture untouched below
    import copy

    t = copy.deepcopy(tiny_tokenizer)
    t.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
    )
    conv = [{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello friend"}]
    ids, labels = encode_conversation(t, conv)
    sup = t.decode([i for i, lab in zip(ids, labels, strict=True) if lab != IGNORE_INDEX])
    assert "Hello friend" in sup and "Hi there" not in sup


def test_lexical_overlap_percent() -> None:
    src = {"d": "a b c d e"}
    syn = {"d": ["a b c x", "y z"]}
    out = ngram_overlap_percent(syn, src, str.split, ns=(2, 3))
    # synthetic tokens: 4 + 2 = 6; matching bigrams: (a,b), (b,c) → 2; trigrams: (a,b,c) → 1
    assert np.isclose(out[2], 100 * 2 / 6) and np.isclose(out[3], 100 * 1 / 6)


def test_factuality_sample_and_scoring(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    with ShardedJsonlWriter(corpus) as w:
        for i in range(10):
            w.write(
                {
                    "doc": f"d{i}",
                    "text": f"### Header\nSentence number {i} is here. Another one {i} follows. Short.",
                }
            )
    n = export_sample(corpus, tmp_path / "s.csv", n=8, seed=0)
    assert n == 8
    rows = list(csv.DictReader((tmp_path / "s.csv").open(encoding="utf-8")))
    assert all("Header" not in r["sentence"] for r in rows)
    for i, r in enumerate(rows):
        r["subjective"] = "yes" if i < 2 else "no"
        r["supported"] = "" if i < 2 else ("yes" if i < 7 else "no")
    with (tmp_path / "a.csv").open("w", encoding="utf-8", newline="") as fh:
        w2 = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w2.writeheader()
        w2.writerows(rows)
    s = score_annotations(tmp_path / "a.csv", n_resamples=500)
    assert s.n_annotated == 8 and np.isclose(s.proportion_subjective, 2 / 8)
    assert s.n_objective == 6 and np.isclose(s.factuality_rate, 5 / 6)


def test_subsample_and_scale_jobs(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    with ShardedJsonlWriter(corpus) as w:
        for _ in range(50):
            w.write({"doc": "d", "kind": "pair", "text": "word " * 40})  # ~50 estimated tokens each
    cdir, n, tokens = _subsample(str(corpus), 500, tmp_path / "sub", seed=0)
    assert tokens >= 500 and n < 50
    cfg = EntiGraphRunConfig.model_validate(
        {"scale": {"grid_tokens": [100, 200]}, "run": {"storage_root": str(tmp_path / "art")}}
    )
    jobs = scale_jobs("cfg.yaml", cfg, ["eval.qa.n_samples=4"], cdir)
    assert len(jobs) == 2 and "synth.subsample_tokens=200" in jobs[1].command
    assert "eval.qa.n_samples=4" in jobs[0].command and "synth.method=existing" in jobs[0].command
    assert [r["status"] for r in collect(cfg)] == ["missing", "missing"]
