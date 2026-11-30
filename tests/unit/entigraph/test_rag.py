"""Open-book RAG (§2.6, Ap. A.4): splitter, retrieval, prompt format, grid search and Oracle RAG."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from csia.core.infer import Generator, HFGenerator, Sample, SamplingParams
from csia.core.llm import Price, PriceTable, RealLLMForbidden
from csia.core.models import ModelConfig, build_causal_lm
from csia.entigraph.data import Article, Corpus, Question, make_fixture_corpus
from csia.entigraph.eval.closed_book_qa import QAEvalConfig
from csia.entigraph.eval.rag import (
    EmbedderConfig,
    GridPoint,
    RAGConfig,
    RAGSetting,
    RerankerConfig,
    RetrievalStore,
    best_grid_point,
    build_rag_prompt,
    estimate_rag_cost,
    estimate_rag_cost_breakdown,
    oracle_context,
    rag_query,
    recall_at_k,
    run_rag_eval,
)
from csia.entigraph.eval.retrieval import (
    CachingEmbedder,
    CohereReranker,
    HashEmbedder,
    LexicalReranker,
    OpenAIEmbedder,
    ScoredChunk,
    chunk_articles,
    metadata_prefix,
    recursive_split,
    select_chunks,
)
from csia.entigraph.prompts import load_prompt

# --------------------------------------------------------------------------- splitter


# Expected outputs derived by hand from langchain_text_splitters 0.2.0 (``RecursiveCharacterTextSplitter._split_text``
# with keep_separator=True and ``TextSplitter._merge_splits``), e.g. for the second case: "\n\n" splits into
# ["Para one.", "\n\nPara two is longer.", "\n\nThree"]; the 21-char middle piece is not < 20, so it is split
# again on "\n" and " " while the pieces around it are merged separately.
@pytest.mark.parametrize(
    ("text", "chunk_size", "expected"),
    [
        ("aaaa bbbb cccc", 9, ["aaaa bbbb", "cccc"]),
        ("Para one.\n\nPara two is longer.\n\nThree", 20, ["Para one.", "Para two is longer.", "Three"]),
        ("ab\n\ncd\n\nef", 7, ["ab\n\ncd", "ef"]),
        ("abcdefghij", 4, ["abcd", "efgh", "ij"]),
        ("hi abcdefgh", 5, ["hi", "abcd", "efgh"]),
        ("one two\nthree four", 100, ["one two\nthree four"]),
        ("", 10, []),
    ],
)
def test_recursive_split_matches_langchain(text: str, chunk_size: int, expected: list[str]) -> None:
    assert recursive_split(text, chunk_size) == expected


@pytest.mark.parametrize("chunk_size", [256, 512, 1024])
def test_recursive_split_properties(chunk_size: int) -> None:
    text = "\n\n".join(a.text for a in make_fixture_corpus(6, 4, seed=1).articles) * 3
    chunks = recursive_split(text, chunk_size)
    assert chunks and all(0 < len(c) <= chunk_size for c in chunks)
    # Non-overlapping, in order: each chunk occurs verbatim after the previous one.
    pos = 0
    for c in chunks:
        found = text.find(c, pos)
        assert found >= pos
        assert text[pos:found].strip() == ""  # only separators/whitespace are dropped between chunks
        pos = found + len(c)
    assert text[pos:].strip() == ""
    assert re.sub(r"\s", "", "".join(chunks)) == re.sub(r"\s", "", text)


def test_recursive_split_rejects_bad_sizes() -> None:
    with pytest.raises(ValueError):
        recursive_split("abc", 0)
    with pytest.raises(ValueError):
        recursive_split("abc", 4, chunk_overlap=5)


def test_metadata_prefix_on_every_chunk() -> None:
    art = Article("Cosmic Yo-Yo", "Rocklynne, Ross", "1950", "word " * 400)
    assert metadata_prefix(art) == "Title: Cosmic Yo-Yo\nAuthor: Ross Rocklynne\nYear Written: 1950\n\n"
    chunks = chunk_articles([art], 256)
    assert len(chunks) > 1
    for c in chunks:
        assert c.text.startswith(metadata_prefix(art))
        assert len(c.text) - len(metadata_prefix(art)) <= 256
        assert c.article_uid == art.uid


def test_duplicate_articles_indexed_once() -> None:
    art = Article("T", "A", "1950", "some text here")
    assert len(chunk_articles([art, Article("T", "A", "1950", "some text here")], 256)) == 1


# --------------------------------------------------------------------------- embedders / rerankers
def test_hash_embedder_is_deterministic_and_normalised() -> None:
    e = HashEmbedder(dim=64)
    a = e.embed_documents(["the brass compass", "a silver violin"])
    b = HashEmbedder(dim=64).embed_queries(["the brass compass", "a silver violin"])
    assert a.shape == (2, 64) and a.dtype == np.float32
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, rtol=1e-6)


class CountingEmbedder(CachingEmbedder):
    def __init__(self, cache_dir: Path) -> None:
        from csia.entigraph.eval.retrieval import EmbeddingCache

        self.model = "counting"
        self.batch_size = 2
        self.calls: list[int] = []
        self.inner = HashEmbedder(dim=16)
        self.cache = EmbeddingCache(cache_dir / "emb.sqlite")

    def _embed_uncached(self, texts: Sequence[str]) -> Any:
        self.calls.append(len(texts))
        return self.inner.embed_documents(texts)


def test_embedding_cache_round_trip(tmp_path: Path) -> None:
    e = CountingEmbedder(tmp_path)
    first = e.embed_documents(["a b", "c d", "e f", "a b"])
    assert sum(e.calls) == 3  # duplicates embedded once, in batches of 2
    again = CountingEmbedder(tmp_path)  # new instance, same on-disk cache
    np.testing.assert_allclose(again.embed_queries(["e f", "a b"]), first[[2, 0]])
    assert again.calls == []


def test_paid_clients_refuse_under_test_guard() -> None:
    with pytest.raises(RealLLMForbidden):
        OpenAIEmbedder()
    with pytest.raises(RealLLMForbidden):
        CohereReranker()


def test_lexical_reranker_prefers_overlap() -> None:
    s = LexicalReranker().score(
        "Mira Varga brass compass", ["Mira Varga carried a brass compass", "a silver violin"]
    )
    assert s[0] > s[1] == 0.0


# --------------------------------------------------------------------------- ordering and recall
def test_best_first_and_best_last_with_ties() -> None:
    retrieved = [
        ScoredChunk(0, 0.1, 0.5),
        ScoredChunk(1, 0.2, 0.9),
        ScoredChunk(2, 0.3, 0.5),
        ScoredChunk(3, 0.4, 0.1),
    ]
    # Stable descending sort: ties keep retrieval order (official get_rerank_results_for_top_k).
    assert [c.chunk for c in select_chunks(retrieved, 3, "best_first")] == [1, 0, 2]
    # best_last = descending then reversed (not an ascending sort).
    assert [c.chunk for c in select_chunks(retrieved, 3, "best_last")] == [2, 0, 1]
    assert [c.chunk for c in select_chunks(retrieved, 16, "best_first")] == [1, 0, 2, 3]


def test_recall_at_8_when_retrieval_is_obvious() -> None:
    corpus = make_fixture_corpus(6, 4, seed=0)
    store = RetrievalStore(corpus.articles, HashEmbedder(), LexicalReranker(), retrieve_k=128)
    idx = store.index(256, corpus.questions())
    assert recall_at_k(idx, corpus.questions(), 8) == 1.0


def test_recall_counts_misses() -> None:
    a, b = Article("Alpha", "X", "1950", "alpha text"), Article("Beta", "Y", "1951", "beta text")
    qa, qb = Question("qa", "Q?", ("w", "x", "y", "z"), "A"), Question("qb", "Q?", ("w", "x", "y", "z"), "A")
    store = RetrievalStore([a, b], HashEmbedder(), LexicalReranker(), retrieve_k=2)
    idx = store.index(256, [(a, qa), (b, qb)])
    # Force: question qb ranks only chunk 0 (article Alpha) on top.
    idx.ranked["qb"] = [ScoredChunk(0, 0.0, 1.0), ScoredChunk(1, 0.0, 0.0)]
    idx.ranked["qa"] = [ScoredChunk(0, 0.0, 1.0), ScoredChunk(1, 0.0, 0.0)]
    assert recall_at_k(idx, [(a, qa), (b, qb)], 1) == 0.5
    assert recall_at_k(idx, [(a, qa), (b, qb)], 8) == 1.0


# --------------------------------------------------------------------------- prompt format
ART = Article("The Lantern", "Doe, Jane", "1950", "Mira lit the lantern.")
Q = Question("q1", "Where did Mira go?", ("Home", "Away", "North", "South"), "C")


def test_query_and_prompt_strings_are_exact() -> None:
    assert rag_query(ART, Q) == (
        '### Question\nIn the context of "The Lantern", written by Jane Doe in 1950, where did Mira go? '
        "There is only one correct choice.\n\n### Choices\nA. Home\nB. Away\nC. North\nD. South\n"
    )
    template = load_prompt("quality_retrieval_icl.txt")
    prompt = build_rag_prompt(template, ART, Q, ["chunk A", "chunk B"])
    tail = (
        "## Example 6\n\n### Instructions\nAnswer the following question using the 2 supporting contexts below.\n\n"
        "*Context 1*\nchunk A\n\n*Context 2*\nchunk B\n\n"
        '### Question\nIn the context of "The Lantern", written by Jane Doe in 1950, where did Mira go? '
        "There is only one correct choice.\n\n### Choices\nA. Home\nB. Away\nC. North\nD. South\n\n"
        "### Thought Process and Answer\nThought process:"
    )
    assert prompt.endswith(tail)
    assert prompt.startswith(
        "## Example 1\n\n### Instructions\nAnswer the following question using the 1 supporting"
    )
    assert prompt == template[: template.index("## Example 6")] + tail


# --------------------------------------------------------------------------- grid search and oracle
def _answer_key(corpus: Corpus) -> dict[str, tuple[str, str]]:
    """Contextualised question text -> (correct letter, a wrong letter)."""
    out = {}
    for a, q in corpus.questions():
        wrong = next(c for c in q.letters if c != q.answer)
        out[a.contextualized(q)] = (q.answer, wrong)
    return out


def _final(prompt: str) -> str:
    """The last instruction block (the ICL examples also say "using the 2 supporting contexts")."""
    return prompt[prompt.rindex("### Instructions") :]


class ScriptedGenerator(Generator):
    """Answers correctly iff ``rule(prompt, params)``; otherwise picks a wrong letter. No model."""

    def __init__(self, corpus: Corpus, rule: Any) -> None:
        self.key = _answer_key(corpus)
        self.rule = rule
        self.tokenizer = None
        self.calls = 0

    def generate(
        self, prompts: Sequence[Any], params: SamplingParams, *, logits_processors: Any = None
    ) -> list[list[Sample]]:
        self.calls += 1
        out = []
        for p in prompts:
            last = p[p.rindex("### Question\n") :]
            right, wrong = next(v for k, v in self.key.items() if k in last)
            letter = right if self.rule(p, params) else wrong
            out.append([Sample(" reasoning ", 3, "stop", f"Answer: {letter}.\n")] * params.n)
        return out


def _cfg(**kw: Any) -> RAGConfig:
    base: dict[str, Any] = {
        "embedder": EmbedderConfig(kind="hash", dim=128),
        "reranker": RerankerConfig(kind="lexical"),
        "chunk_sizes": [256],
        "top_ks": [1, 2],
        "orders": ["best_first", "best_last"],
        "temperatures": [0.1, 0.3],
        "cache_dir": None,
        "qa": QAEvalConfig(n_samples=2, bootstrap_resamples=200),
    }
    base.update(kw)
    return RAGConfig(**base)


def test_grid_search_picks_argmax(tmp_path: Path) -> None:
    corpus = make_fixture_corpus(6, 4, seed=0)
    # Correct only with 2 contexts at temperature 0.3: the grid must find (k=2, t=0.3).
    gen = ScriptedGenerator(
        corpus,
        lambda p, sp: "using the 2 supporting contexts" in _final(p) and sp.temperature == 0.3,
    )
    res = run_rag_eval(
        gen, corpus, _cfg(chunk_sizes=[256, 512]), tmp_path, validation_fraction=0.25, split_seed=0
    )
    assert len(res.grid) == 2 * 2 * 2 * 2
    assert (res.best.top_k, res.best.temperature) == (2, 0.3)
    assert res.best.chunk_size == 256 and res.best.order == "best_first"  # ties: first in grid order
    assert res.validation_accuracy == 1.0 and res.test.accuracy == 1.0
    assert all(p.accuracy == 0.0 for p in res.grid if (p.setting.top_k, p.setting.temperature) != (2, 0.3))
    assert res.n_all == corpus.n_questions() and res.all_accuracy == 1.0
    assert res.recall_at_k == 1.0 and set(res.recall_by_chunk_size) == {256, 512}
    rows = [
        json.loads(line) for line in (tmp_path / "rag_grid.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 16 and {"chunk_size", "top_k", "order", "temperature", "accuracy"} <= set(rows[0])
    summary = json.loads((tmp_path / "rag_result.json").read_text(encoding="utf-8"))
    assert summary["best"]["top_k"] == 2 and "recall_at_8" in summary
    assert (tmp_path / "grid" / "cs256-k2-best_first-t0.3.jsonl").exists() and (
        tmp_path / "test.jsonl"
    ).exists()


def test_best_grid_point_ignores_nan_and_keeps_first_tie() -> None:
    s = [RAGSetting(256, k, "best_first", 0.1) for k in (1, 2, 4)]
    grid = [
        GridPoint(s[0], float("nan"), 1.0, 1.0, 0),
        GridPoint(s[1], 0.5, 0, 0, 4),
        GridPoint(s[2], 0.5, 0, 0, 4),
    ]
    assert best_grid_point(grid).setting.top_k == 2


def test_oracle_rag_puts_whole_article_in_context(tmp_path: Path) -> None:
    corpus = make_fixture_corpus(4, 4, seed=0)
    texts = [oracle_context(a) for a in corpus.articles]
    assert texts[0] == metadata_prefix(corpus.articles[0]) + corpus.articles[0].text
    gen = ScriptedGenerator(
        corpus,
        lambda p, sp: (
            "using the 1 supporting contexts" in _final(p)
            and any(f"*Context 1*\n{t}\n\n" in _final(p) for t in texts)
        ),
    )
    cfg = _cfg(
        top_ks=[2], orders=["best_first"], temperatures=[0.1], oracle=True, oracle_temperatures=[0.5, 0.7]
    )
    res = run_rag_eval(gen, corpus, cfg, tmp_path, validation_fraction=0.25)
    assert res.test.accuracy == 0.0  # k=2 RAG never satisfies the oracle rule
    assert res.oracle_test is not None and res.oracle_test.accuracy == 1.0
    assert res.oracle_best is not None and res.oracle_best.chunk_size is None
    assert res.oracle_best.temperature == 0.5 and len(res.oracle_grid) == 2
    assert (tmp_path / "oracle_test.jsonl").exists() and "oracle" in json.loads(
        (tmp_path / "rag_result.json").read_text(encoding="utf-8")
    )


class CountingReranker(LexicalReranker):
    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        self.calls += 1
        return super().score(query, documents)


def test_rerank_once_per_query_and_disk_cache(tmp_path: Path) -> None:
    corpus = make_fixture_corpus(4, 3, seed=0)
    gen = ScriptedGenerator(corpus, lambda p, sp: True)
    cfg = _cfg(cache_dir=str(tmp_path / "cache"), top_ks=[1, 2, 4])
    rr = CountingReranker()
    run_rag_eval(gen, corpus, cfg, tmp_path / "a", validation_fraction=0.25, reranker=rr)
    assert rr.calls == corpus.n_questions()  # not once per (k, order, temperature)
    rr2 = CountingReranker()
    res = run_rag_eval(gen, corpus, cfg, tmp_path / "b", validation_fraction=0.25, reranker=rr2)
    assert rr2.calls == 0 and res.test.accuracy == 1.0  # served from the rerank cache


def test_empty_validation_split_is_an_error(tmp_path: Path) -> None:
    corpus = make_fixture_corpus(2, 2, seed=0)
    with pytest.raises(ValueError, match="validation"):
        run_rag_eval(
            ScriptedGenerator(corpus, lambda p, sp: True), corpus, _cfg(), tmp_path, validation_fraction=0.0
        )


def test_run_with_tiny_model(tmp_path: Path, tiny_tokenizer: Any) -> None:
    """Plumbing with a real HF generator (tiny models rarely produce a valid answer)."""
    model = build_causal_lm(
        ModelConfig(
            arch="gpt2", vocab_size=len(tiny_tokenizer), d_model=32, n_layers=1, n_heads=2, max_seq_len=1024
        ),
        eos_token_id=tiny_tokenizer.eos_token_id,
        pad_token_id=tiny_tokenizer.pad_token_id,
    )
    gen = HFGenerator(model, tiny_tokenizer, batch_size=4)
    corpus = make_fixture_corpus(3, 2, seed=0)
    template = "Use the {k_icl_retrieval_chunks} contexts.\n\n{contexts}{formatted_question_and_choices}"
    cfg = _cfg(
        top_ks=[1],
        orders=["best_first"],
        temperatures=[0.7],
        oracle=False,
        qa=QAEvalConfig(n_samples=4, max_new_tokens=8, batch_size=4, bootstrap_resamples=100),
    )
    res = run_rag_eval(gen, corpus, cfg, tmp_path, validation_fraction=0.34, template=template)
    assert len(res.grid) == 1 and res.test.n_questions == 4 and 0.0 <= res.test.parse_error_rate <= 1.0
    assert res.n_all == corpus.n_questions()
    rows = (tmp_path / "test.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == res.test.n_questions and json.loads(rows[0])["n_samples"] == 4


# --------------------------------------------------------------------------- cost estimate
def test_estimate_rag_cost() -> None:
    corpus = make_fixture_corpus(6, 4, seed=0)
    cfg = RAGConfig(cache_dir=None)  # openai + cohere, the thesis setup
    unpriced = estimate_rag_cost(corpus, cfg)
    assert unpriced.n_requests > 0 and unpriced.input_tokens > 0 and unpriced.usd is None
    prices = PriceTable({"text-embedding-3-large": Price(0.13, 0.0)})
    parts = estimate_rag_cost_breakdown(corpus, cfg, prices=prices, rerank_usd_per_search=0.002)
    assert parts["embeddings"].usd is not None and parts["embeddings"].usd > 0
    # K=128 > chunks in the fixture, so one search unit per query and chunk size.
    assert parts["rerank"].usd == pytest.approx(0.002 * corpus.n_questions() * 3)
    local = estimate_rag_cost(corpus, _cfg())
    assert local.n_requests == 0 and local.usd == 0.0
