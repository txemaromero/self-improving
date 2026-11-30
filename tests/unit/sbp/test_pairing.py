"""SBP step 1 (nearest-neighbour pairing, App. B.1.1): embedding store, Fig. B.1 sharded search, alpha
threshold, 13-shingle near-duplicate rule, Fig. B.2 helpers and the end-to-end ``run_pairing``.

The corpus is ~300 synthetic "web" documents over 15 topics (same-topic documents share vocabulary), plus
15 near-duplicates (a copy with 3 words changed near the start) and 15 permutations (same words, shuffled:
identical bag of words, no long shared span). Embeddings use HashEmbedder; nothing is downloaded.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from csia.core.data import ShardedJsonlWriter
from csia.core.embed import HashEmbedder
from csia.core.jobs import LocalRunner
from csia.core.text import normalize
from csia.sbp.pairing import PairingConfig, run_pairing
from csia.sbp.pairing.analysis import BinSampler, Histogram, bin_of, rates_by_bin, sample_edges
from csia.sbp.pairing.ann_faiss import FaissIndex, factory_string
from csia.sbp.pairing.config import AnnConfig, DedupConfig, EmbeddingConfig, ThresholdConfig
from csia.sbp.pairing.dedup_shingles import (
    NearDuplicateFilter,
    SentencePieceTokenizer,
    WordTokenizer,
    build_shingle_tokenizer,
    is_near_duplicate,
)
from csia.sbp.pairing.embed import CorpusTexts, EmbeddingStore, embed_corpus, iter_corpus
from csia.sbp.pairing.sharded import (
    aggregate,
    launch,
    main,
    make_jobs,
    merge_topk,
    partial_path,
    plan,
    run_local,
)
from csia.sbp.pairing.threshold import PairArrays, cap_per_d1, drop_symmetric, read_pairs, select_pairs

# --------------------------------------------------------------------------- synthetic web corpus
SYL = [
    "ka",
    "lo",
    "mi",
    "ru",
    "te",
    "so",
    "na",
    "vi",
    "po",
    "da",
    "ze",
    "fu",
    "gi",
    "be",
    "xo",
    "wa",
    "ty",
    "qe",
]
N_TOPICS, PER_TOPIC, N_DUPS, N_SHUF = 15, 18, 15, 15


@dataclass
class WebCorpus:
    dir: Path
    docs: list[str]
    topic: np.ndarray
    near_dups: list[tuple[int, int]]  # (copy, source)
    shuffles: list[tuple[int, int]]  # (permutation, source)


def _make_docs(seed: int = 0) -> tuple[list[str], list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    rng = random.Random(seed)
    seen: set[str] = set()

    def fresh() -> str:
        while True:
            w = "".join(rng.choice(SYL) for _ in range(rng.randint(2, 3)))
            if w not in seen:
                seen.add(w)
                return w

    common = [fresh() for _ in range(40)]
    vocab = [[fresh() for _ in range(30)] for _ in range(N_TOPICS)]
    docs: list[str] = []
    topic: list[int] = []
    for t in range(N_TOPICS):
        for _ in range(PER_TOPIC):
            words = []
            for i in range(rng.randint(70, 100)):
                words.append(rng.choice(vocab[t]) if rng.random() < 0.65 else rng.choice(common))
                if i % 11 == 10:
                    words[-1] += "."
                if rng.random() < 0.03:
                    words.append(str(rng.randint(1, 2025)))
            docs.append(" ".join(words).capitalize())
            topic.append(t)
    near, shuf = [], []
    for t in range(N_DUPS):  # copy of topic t's first document with 3 words changed in the first 25
        src = t * PER_TOPIC
        words = docs[src].split()
        for pos in rng.sample(range(25), 3):
            words[pos] = rng.choice(vocab[t])
        near.append((len(docs), src))
        docs.append(" ".join(words))
        topic.append(t)
    for t in range(N_SHUF):  # permutation of topic t's second document
        src = t * PER_TOPIC + 1
        words = docs[src].split()
        rng.shuffle(words)
        shuf.append((len(docs), src))
        docs.append(" ".join(words))
        topic.append(t)
    return docs, topic, near, shuf


def write_corpus(directory: Path, docs: list[str], records_per_shard: int = 64) -> Path:
    with ShardedJsonlWriter(directory, records_per_shard=records_per_shard) as w:
        for i, text in enumerate(docs):
            w.write({"id": i, "text": text})
    return directory


@pytest.fixture(scope="module")
def web(tmp_path_factory: pytest.TempPathFactory) -> WebCorpus:
    docs, topic, near, shuf = _make_docs()
    d = write_corpus(tmp_path_factory.mktemp("web") / "d_pretrain", docs)
    return WebCorpus(d, docs, np.asarray(topic), near, shuf)


@pytest.fixture(scope="module")
def embedded(web: WebCorpus, tmp_path_factory: pytest.TempPathFactory) -> Path:
    wd = tmp_path_factory.mktemp("embedded")
    embed_corpus(web.dir, wd / "embeddings", HashEmbedder(256), EmbeddingConfig(chunk_size=64))
    return wd


def fresh_workdir(embedded: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(embedded / "embeddings", dest / "embeddings")
    return dest


def flat(**kw: object) -> AnnConfig:
    base: dict[str, object] = {
        "index": "flat",
        "quantization": "none",
        "top_k": 10,
        "key_shards": 1,
        "value_shards": 1,
    }
    base.update(kw)
    return AnnConfig(**base)  # type: ignore[arg-type]


def exact_topk(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    s = x @ x.T
    np.fill_diagonal(s, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")[:, :k]
    return order, np.take_along_axis(s, order, axis=1)


# --------------------------------------------------------------------------- config and plan
def test_config_defaults_are_the_thesis_values() -> None:
    cfg = PairingConfig()
    assert cfg.embedder.model == "Qwen/Qwen3-Embedding-0.6B"  # App. B.1.1
    assert (cfg.ann.top_k, cfg.ann.key_shards, cfg.ann.value_shards) == (200, 1024, 32)  # Fig. B.1
    assert (cfg.ann.index, cfg.ann.quantization) == ("ivf", "sq8")  # sqrt(N)-leaf tree, 8-bit
    assert (
        cfg.threshold.alpha == 0.75 and cfg.dedup.shingle_k == 13 and cfg.dedup.tokenizer == "sentencepiece"
    )
    assert cfg.ann.leaves(1_875_000) == math.ceil(math.sqrt(1_875_000))  # 60M docs / 32 value shards
    with pytest.raises(ValidationError):
        PairingConfig(ann={"top_k": 200, "bogus": 1})  # type: ignore[arg-type]


def test_plan_is_contiguous_balanced_and_clamped() -> None:
    p = plan(10, 4, 3)
    assert p.key_ranges == ((0, 3), (3, 6), (6, 8), (8, 10))
    assert p.value_ranges == ((0, 4), (4, 7), (7, 10))
    big = plan(60_000_000, 1024, 32)  # Fig. B.1 at 1T-scale
    sizes = [b - a for a, b in big.key_ranges]
    assert big.n_key_shards == 1024 and big.n_value_shards == 32 and max(sizes) - min(sizes) <= 1
    assert big.key_ranges[-1][1] == 60_000_000
    assert plan(5, 1024, 32).n_key_shards == 5  # clamped to the corpus size


# --------------------------------------------------------------------------- top-k merging
def test_merge_topk_matches_brute_force_with_ties_and_padding() -> None:
    rng = np.random.default_rng(0)
    ids = rng.permutation(60).reshape(3, 20).astype(np.int64)
    scores = np.round(rng.random((3, 20)), 1).astype(np.float32)  # many ties
    ids[0, :5] = -1  # padding
    got_i, got_s = merge_topk(ids, scores, 8)
    for r in range(3):
        cand = sorted((-float(s), int(i)) for i, s in zip(ids[r], scores[r], strict=True) if i >= 0)[:8]
        assert got_i[r].tolist() == [i for _, i in cand]
        np.testing.assert_allclose(got_s[r], [-s for s, _ in cand])
    pad_i, pad_s = merge_topk(ids[:, :3], scores[:, :3], 5)
    assert pad_i.shape == (3, 5) and (pad_i[0] == -1).all() and np.isneginf(pad_s[0]).all()


def test_neighbours_are_mostly_same_topic_and_never_self(
    web: WebCorpus, embedded: Path, tmp_path: Path
) -> None:
    wd = fresh_workdir(embedded, tmp_path)
    ids, scores = run_local(wd, flat(top_k=5))
    assert ids.shape == (len(web.docs), 5)
    assert not (ids == np.arange(len(web.docs))[:, None]).any()  # self-exclusion
    assert (web.topic[ids] == web.topic[:, None]).mean() > 0.95
    assert (np.diff(scores, axis=1) <= 1e-6).all()  # best first
    for dup, src in web.near_dups + web.shuffles:
        assert ids[dup, 0] == src and scores[dup, 0] > 0.9


def test_sharded_flat_search_equals_single_shard(embedded: Path, tmp_path: Path) -> None:
    single_i, single_s = run_local(fresh_workdir(embedded, tmp_path / "one"), flat(top_k=12))
    shard_i, shard_s = run_local(
        fresh_workdir(embedded, tmp_path / "many"), flat(top_k=12, key_shards=4, value_shards=3)
    )
    assert len(list((tmp_path / "many" / "ann" / "partial").glob("*.npz"))) == 12
    np.testing.assert_allclose(shard_s, single_s, atol=1e-5)
    exact_i, exact_s = exact_topk(EmbeddingStore(tmp_path / "one" / "embeddings").load_range(0, 300), 12)
    np.testing.assert_allclose(shard_s, exact_s, atol=1e-5)
    # Permuted documents have the same bag of words, so their vectors tie up to float rounding; a tie at the
    # k-th place may be cut either way. Compare the ids scoring strictly above each row's boundary.
    above = shard_s > exact_s[:, -1:] + 1e-5
    assert above.mean() > 0.8
    for r in range(shard_i.shape[0]):
        want = set(exact_i[r, : int(above[r].sum())].tolist())
        assert set(shard_i[r, above[r]].tolist()) == want == set(single_i[r, above[r]].tolist())


@pytest.mark.parametrize(
    ("index", "quant", "min_recall"),
    [
        ("ivf", "none", 0.8),
        ("ivf", "sq8", 0.8),
        ("flat", "sq8", 0.95),
        ("hnsw", "none", 0.9),
        ("ivf", "pq", 0.4),
    ],
)
def test_faiss_index_kinds(embedded: Path, tmp_path: Path, index: str, quant: str, min_recall: float) -> None:
    x = EmbeddingStore(embedded / "embeddings").load_range(0, 300)
    cfg = AnnConfig(index=index, quantization=quant, pq_m=16, pq_nbits=4, top_k=10)  # type: ignore[arg-type]
    idx = FaissIndex.build(x, cfg)
    if index == "ivf":
        assert idx.factory.startswith(f"IVF{math.ceil(math.sqrt(300))},")  # sqrt(N) leaves (App. B.1.1)
        assert idx.nprobe == math.ceil(math.sqrt(18))
    got, _ = idx.search(x, 11)
    exact = np.argsort(-(x @ x.T), axis=1)[:, :11]
    recall = np.mean([len(set(g) & set(e)) / 11 for g, e in zip(got.tolist(), exact.tolist(), strict=True)])
    assert recall >= min_recall
    idx.save(tmp_path / "ix")
    again = FaissIndex.load(tmp_path / "ix", cfg)
    np.testing.assert_array_equal(again.search(x[:7], 5)[0], idx.search(x[:7], 5)[0])
    # fewer vectors than k: padded with -1 / -inf
    small = FaissIndex.build(x[:3], flat())
    pi, ps = small.search(x[:2], 5)
    assert (pi[:, 3:] == -1).all() and np.isneginf(ps[:, 3:]).all()


def test_factory_strings_and_invalid_combinations() -> None:
    assert factory_string(AnnConfig(index="flat", quantization="none"), 100, 64) == "Flat"
    assert factory_string(AnnConfig(index="ivf", quantization="sq8"), 100, 64) == "IVF10,SQ8"
    assert factory_string(AnnConfig(index="ivf", quantization="pq", pq_m=8), 100, 64) == "IVF10,PQ8x8"
    with pytest.raises(ValueError):
        factory_string(AnnConfig(quantization="pq", pq_m=7), 100, 64)
    with pytest.raises(ValueError):
        factory_string(AnnConfig(index="hnsw", quantization="pq"), 100, 64)


@pytest.mark.skipif(importlib.util.find_spec("scann") is not None, reason="ScaNN is installed")
def test_scann_backend_raises_a_clear_error(embedded: Path, tmp_path: Path) -> None:
    wd = fresh_workdir(embedded, tmp_path)
    with pytest.raises(ImportError, match="ScaNN"):
        run_local(wd, AnnConfig(backend="scann", index="ivf", top_k=5, key_shards=1, value_shards=1))


# --------------------------------------------------------------------------- jobs entry point
def test_shard_jobs_run_as_subprocesses_through_local_runner(embedded: Path, tmp_path: Path) -> None:
    cfg = flat(top_k=8, key_shards=2, value_shards=2)
    wd = fresh_workdir(embedded, tmp_path / "jobs")
    builds, searches = make_jobs(wd, cfg)
    assert len(builds) == 2 and len(searches) == 4
    assert searches[0].command[:3] == (sys.executable, "-m", "csia.sbp.pairing.sharded")
    results = launch(wd, cfg, LocalRunner(tmp_path / "logs", max_parallel=4))
    assert len(results) == 6 and all(partial_path(wd, k, v).exists() for k in range(2) for v in range(2))
    assert main(["--work-dir", str(wd), "--config", str(wd / "ann" / "config.json"), "--aggregate"]) == 0
    jobs_i, jobs_s = aggregate(wd, cfg)
    ref_i, ref_s = run_local(fresh_workdir(embedded, tmp_path / "inproc"), cfg)
    np.testing.assert_array_equal(jobs_i, ref_i)
    np.testing.assert_allclose(jobs_s, ref_s)
    # a finished job is not re-run (csia.core.jobs result files)
    again = LocalRunner(tmp_path / "logs").run(searches)
    assert [r.duration_s for r in again] == [r.duration_s for r in results[2:]]


def test_changed_ann_config_is_refused_on_existing_state(embedded: Path, tmp_path: Path) -> None:
    wd = fresh_workdir(embedded, tmp_path)
    run_local(wd, flat(top_k=5))
    run_local(wd, flat(top_k=5, search_batch_size=7))  # execution knobs do not invalidate results
    with pytest.raises(ValueError, match="different plan or ANN config"):
        run_local(wd, flat(top_k=6))


# --------------------------------------------------------------------------- embedding store
class CountingEmbedder(HashEmbedder):
    def __init__(self) -> None:
        super().__init__(dim=64)
        self.calls = 0
        self.embedded = 0

    def embed(self, texts):  # type: ignore[no-untyped-def,override]
        self.calls += 1
        self.embedded += len(texts)
        return super().embed(texts)


def test_embedding_is_chunked_and_resumable(web: WebCorpus, tmp_path: Path) -> None:
    out = tmp_path / "emb"
    first = CountingEmbedder()
    m = embed_corpus(web.dir, out, first, EmbeddingConfig(chunk_size=50))
    assert [(p.start, p.end) for p in m.parts] == [(i * 50, (i + 1) * 50) for i in range(6)]
    assert first.embedded == 300 and len(list(out.glob("part-*.npy"))) == 6
    full = EmbeddingStore(out).load_range(0, 300)
    np.testing.assert_allclose(full, HashEmbedder(64).embed(web.docs), atol=1e-6)
    (out / "part-00002.npy").unlink()  # simulate a crash: one part and the manifest are missing
    (out / "manifest.json").unlink()
    second = CountingEmbedder()
    embed_corpus(web.dir, out, second, EmbeddingConfig(chunk_size=50))
    assert second.embedded == 50  # only the missing part
    third = CountingEmbedder()
    embed_corpus(web.dir, out, third, EmbeddingConfig(chunk_size=50))
    assert third.calls == 0  # finished store is reused as is
    np.testing.assert_array_equal(EmbeddingStore(out).load_range(0, 300), full)
    np.testing.assert_array_equal(EmbeddingStore(out).load_range(45, 105), full[45:105])  # across parts
    with pytest.raises(ValueError, match="fresh directory"):
        embed_corpus(web.dir, out, HashEmbedder(dim=32), EmbeddingConfig(chunk_size=50))


def test_float16_store_is_renormalised(web: WebCorpus, tmp_path: Path) -> None:
    embed_corpus(
        web.dir, tmp_path / "e16", HashEmbedder(128), EmbeddingConfig(chunk_size=128, dtype="float16")
    )
    assert np.load(tmp_path / "e16" / "part-00000.npy").dtype == np.float16
    x = EmbeddingStore(tmp_path / "e16").load_range(0, 300)
    assert x.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-6)


def test_corpus_access_offsets_memory_and_dense_ids(web: WebCorpus, tmp_path: Path) -> None:
    mem = CorpusTexts(web.dir, in_memory=True)
    with CorpusTexts(web.dir, in_memory=False) as seek:
        for i in (0, 63, 64, 150, 299, 7):
            assert seek[i] == mem[i] == web.docs[i]
        with pytest.raises(IndexError):
            seek[300]
    bad = tmp_path / "bad"
    with ShardedJsonlWriter(bad) as w:
        w.write({"id": 0, "text": "a"})
        w.write({"id": 2, "text": "b"})
    with pytest.raises(ValueError, match="dense"):
        list(iter_corpus(bad))


# --------------------------------------------------------------------------- threshold
def test_threshold_is_strict_and_ignores_padding_and_self() -> None:
    ids = np.array([[5, 6, 7, 8, -1], [0, 1, 2, 3, 4]], dtype=np.int64)
    scores = np.array([[0.9, 0.7500001, 0.75, 0.6, -np.inf], [0.99, 0.95, 0.8, 0.76, 0.2]], dtype=np.float32)
    pairs = select_pairs(10, ids, scores, alpha=0.75)
    # 0.75 itself is not > 0.75 (Eq. 3.2); row 1 is d1 = 11 and has no self entry here
    assert list(zip(pairs.d1.tolist(), pairs.d2.tolist(), strict=True)) == [
        (10, 5),
        (10, 6),
        (11, 0),
        (11, 1),
        (11, 2),
        (11, 3),
    ]
    assert (pairs.sim > np.float32(0.75)).all()
    selfish = select_pairs(0, np.array([[0, 1]]), np.array([[1.0, 0.9]], dtype=np.float32))
    assert selfish.d2.tolist() == [1]
    capped = select_pairs(10, ids, scores, alpha=0.75, max_pairs_per_d1=2)
    assert capped.d2.tolist() == [5, 6, 0, 1]
    assert len(select_pairs(0, ids, scores, alpha=0.999)) == 0


def test_cap_per_d1_and_drop_symmetric() -> None:
    p = PairArrays(
        np.array([1, 1, 1, 2, 2, 3], np.int64),
        np.array([2, 3, 4, 1, 5, 1], np.int64),
        np.arange(6, 0, -1).astype(np.float32),
    )
    assert cap_per_d1(p, 2).d2.tolist() == [2, 3, 1, 5, 1]
    assert cap_per_d1(p, 1).d1.tolist() == [1, 2, 3]
    assert cap_per_d1(p, None) is p
    sym = drop_symmetric(p)
    assert list(zip(sym.d1.tolist(), sym.d2.tolist(), strict=True)) == [(1, 2), (1, 3), (1, 4), (2, 5)]


# --------------------------------------------------------------------------- 13-shingle rule
def _words(n: int, prefix: str) -> list[str]:
    return [f"{prefix}{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(n)]


@pytest.mark.parametrize(("copied", "removed"), [(13, True), (12, False)])
def test_shingle_rule_on_normalised_words(copied: int, removed: bool) -> None:
    d1_words = _words(40, "w")
    d1 = " ".join(d1_words) + "."
    # the copy differs in case, punctuation and numbers: all removed by normalisation (App. B.1.1)
    span = [
        w.upper() + ("," if i % 4 == 0 else "") + (" 42" if i == 5 else "")
        for i, w in enumerate(d1_words[10 : 10 + copied])
    ]
    d2 = " ".join(_words(8, "f") + span + _words(8, "g"))
    assert is_near_duplicate(d1, d2, WordTokenizer(), k=13) is removed
    texts = [d1, d2]
    flt = NearDuplicateFilter(WordTokenizer(), texts, k=13)
    kept, mask = flt.filter(
        PairArrays(np.array([0], np.int64), np.array([1], np.int64), np.array([0.9], np.float32))
    )
    assert mask.tolist() == [removed] and len(kept) == (0 if removed else 1)


def _longest_common_run(a: list[int], b: list[int]) -> int:
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def test_sentencepiece_trained_offline_and_13_piece_rule(web: WebCorpus, tmp_path: Path) -> None:
    cfg = DedupConfig(sp_vocab_size=400, sp_sample_docs=200, sp_num_threads=1)
    tok = build_shingle_tokenizer(cfg, corpus_dir=web.dir, work_dir=tmp_path)
    assert isinstance(tok, SentencePieceTokenizer) and (tmp_path / "dedup" / "spm.model").exists()
    assert 50 < tok.vocab_size <= 400 and tok.name.startswith("sentencepiece:")
    assert (
        tok(web.docs[3])
        == tok(web.docs[3])
        == SentencePieceTokenizer(tmp_path / "dedup" / "spm.model")(web.docs[3])
    )
    assert tok("Ka-LO, 2024 mi!") == tok("ka lo mi")  # normalised before tokenising
    assert (
        build_shingle_tokenizer(
            cfg.model_copy(update={"sentencepiece_model": str(tmp_path / "dedup" / "spm.model")})
        ).name
        == tok.name
    )

    d1 = web.docs[5]
    words = normalize(d1).split()
    d1_ids = tok(d1)
    filler_l, filler_r = "hjc chj jch", "cjh hcj jjh"  # letters absent from the corpus
    found: dict[int, bool] = {}
    for start in range(len(words)):
        for end in range(start + 1, len(words) + 1):
            n_pieces = len(tok(" ".join(words[start:end])))
            if n_pieces > 13:
                break
            if n_pieces in (12, 13) and n_pieces not in found:
                d2 = f"{filler_l} {' '.join(words[start:end])} {filler_r}"
                if _longest_common_run(d1_ids, tok(d2)) == n_pieces:  # no accidental match at the edges
                    found[n_pieces] = is_near_duplicate(d1, d2, tok, k=13)
        if len(found) == 2:
            break
    assert found == {13: True, 12: False}


def test_words_tokenizer_only_when_configured() -> None:
    assert isinstance(build_shingle_tokenizer(DedupConfig(tokenizer="words")), WordTokenizer)
    with pytest.raises(ValueError, match="corpus_dir"):
        build_shingle_tokenizer(DedupConfig())


# --------------------------------------------------------------------------- Fig. B.2 helpers
def test_histogram_bins_sampler_and_rates() -> None:
    edges = sample_edges(0.3, 1.0, 0.05)
    assert len(edges) == 15 and edges[0] == 0.3 and edges[-1] == 1.0
    assert bin_of([0.29, 0.3, 0.349, 0.35, 1.0, 1.01], edges).tolist() == [-1, 0, 0, 1, 13, -1]
    h = Histogram(edges)
    h.add([0.1, 0.31, 0.99, 1.0, 1.2])
    assert h.below == 1 and h.above == 1 and sum(h.counts) == 3 and h.total == 5

    rng = np.random.default_rng(1)
    sims = rng.uniform(0.2, 1.0, 5000).astype(np.float32)
    d1, d2 = np.arange(5000), np.arange(5000) + 1
    one = BinSampler(edges, 7, seed=3)
    one.add(d1, d2, sims)
    two = BinSampler(edges, 7, seed=3)
    two.add(d1[:1234], d2[:1234], sims[:1234])
    two.add(d1[1234:], d2[1234:], sims[1234:])
    assert one.samples() == two.samples()  # independent of how the stream is split into shards
    counts = one.bin_counts()
    assert all(c["sampled"] == 7 for c in counts) and sum(c["candidates"] for c in counts) == int(
        (sims >= 0.3).sum()
    )
    assert all(r["bin_lo"] <= r["sim"] <= r["bin_hi"] for r in one.samples())

    recs = [{"bin_lo": 0.8, "bin_hi": 0.85, "dup": True}, {"bin_lo": 0.8, "bin_hi": 0.85, "dup": False}]
    recs.append({"bin_lo": 0.95, "bin_hi": 1.0, "dup": True})
    recs.append({"bin_lo": 0.95, "bin_hi": 1.0, "dup": None})  # not judged
    assert rates_by_bin(recs, "dup") == [
        {"bin_lo": 0.8, "bin_hi": 0.85, "n": 2, "n_flagged": 1, "rate": 0.5},
        {"bin_lo": 0.95, "bin_hi": 1.0, "n": 1, "n_flagged": 1, "rate": 1.0},
    ]


# --------------------------------------------------------------------------- end to end
def test_run_pairing_end_to_end(web: WebCorpus, tmp_path: Path) -> None:
    cfg = PairingConfig(
        embedder={"kind": "hash", "dim": 256},
        embedding=EmbeddingConfig(chunk_size=128),
        ann=flat(top_k=20, key_shards=3, value_shards=2),
        threshold=ThresholdConfig(alpha=0.75),
        dedup=DedupConfig(sp_vocab_size=400, sp_sample_docs=300, sp_num_threads=1),
        analysis={"samples_per_bin": 5, "max_chars": 80},
    )
    res = run_pairing(web.dir, tmp_path / "pairing", cfg)
    st = res.stats
    assert st["n_docs"] == 300 and st["n_candidates"] == 300 * 20 and st["ann"]["key_shards"] == 3
    assert st["n_pairs"] == st["n_above_alpha"] - st["n_removed_near_duplicates"] > 0
    assert st["dedup"]["tokenizer"].startswith("sentencepiece") and st["dedup"]["shingle_k"] == 13
    hist = st["candidate_similarity_histogram"]
    assert hist["total"] == 6000 and hist["above"] == 0  # sim 1.0000001 (permutations) lands in the top bin

    lines = [json.loads(x) for x in res.pairs_path.read_text(encoding="utf-8").splitlines()]
    assert all(set(r) == {"d1", "d2", "sim"} for r in lines)
    pairs = read_pairs(res.pairs_path)
    assert len(pairs) == st["n_pairs"] and (pairs.sim > 0.75).all() and (pairs.d1 != pairs.d2).all()
    got = set(zip(pairs.d1.tolist(), pairs.d2.tolist(), strict=True))
    # near-duplicates are above alpha but removed by the 13-shingle rule, in both directions
    for dup, src in web.near_dups:
        assert (dup, src) not in got and (src, dup) not in got
    assert st["n_removed_near_duplicates"] >= 2 * len(web.near_dups)
    # permutations have the same bag of words (sim ~1) but no shared 13-token span: kept
    for shuf, src in web.shuffles:
        assert (shuf, src) in got and (src, shuf) in got
    removed_by_bin = sum(b["n_removed"] for b in st["near_duplicate_rate_by_bin"])
    assert removed_by_bin == st["n_removed_near_duplicates"]

    samples = [json.loads(x) for x in res.samples_path.read_text(encoding="utf-8").splitlines()]  # type: ignore[union-attr]
    assert samples and all(
        len(s["text1"]) <= 80 and {"d1", "d2", "sim", "bin_lo", "bin_hi"} <= set(s) for s in samples
    )
    per_bin: dict[float, int] = {}
    for s in samples:
        per_bin[s["bin_lo"]] = per_bin.get(s["bin_lo"], 0) + 1
    assert max(per_bin.values()) <= 5

    again = run_pairing(web.dir, tmp_path / "pairing", cfg)  # finished: returned from disk
    assert again.stats == st
    summary = again.to_dict()
    assert summary["pairs_path"] == str(res.pairs_path) and summary["n_pairs"] == st["n_pairs"]
    json.dumps(summary)

    no_dedup = run_pairing(
        web.dir,
        tmp_path / "nodedup",
        cfg.model_copy(
            update={"dedup": DedupConfig(enabled=False), "threshold": ThresholdConfig(max_pairs_per_d1=1)}
        ),
        embedder=HashEmbedder(256),
    )
    assert no_dedup.stats["n_removed_near_duplicates"] == 0
    assert no_dedup.n_pairs == no_dedup.stats["n_d1_with_pairs"]  # one pair per d1
