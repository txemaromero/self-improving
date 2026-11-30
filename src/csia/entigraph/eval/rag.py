"""Open-book RAG evaluation on QuALITY (§2.6, Ap. A.4).

Pipeline (Ap. A.4): (1) offline, split every article into non-overlapping chunks of ``chunk_size``
characters with the metadata prefix, embed them and index them in FAISS (Euclidean distance); (2) per
question, embed the contextualised question with its choices, retrieve ``K = 128`` chunks, rerank all of
them and keep the top ``k``, ordered ``best_first`` or ``best_last``; (3) place the contexts *before* the
question in the few-shot chain-of-thought prompt and score with the closed-book protocol (64 samples, keep
the ones ending in a valid ``Answer: X.``, pick one at random; Ap. A.7.1).

Hyperparameters (Ap. A.4.3) are tuned independently per model by grid search on the validation split
(DECISIONS D-EG-7) over ``chunk_size ∈ {256, 512, 1024}``, ``k ∈ {1, 2, 4, 8, 16}``,
``order ∈ {best_first, best_last}`` and temperature ``∈ {0.1, 0.3, 0.5, 0.7}``; the best validation accuracy
picks the configuration reported on the test split. As in the official code (``evaluation.py``), each chunk
size is embedded once and the ``K`` retrieved chunks of every query are reranked once; every ``(k, order)``
is then a post-hoc selection, so the grid only re-runs the LM.

Formatting follows the official implementation (github.com/ZitongYang/Synthetic_Continued_Pretraining,
``inference/retrieval.py``, ``tasks/quality.py``; Apache-2.0): the retrieval query is the question with its
document context and choices, without the thought-process suffix, with ``sep_after_question='\\n\\n'``; the
prompt is ``utils/prompts/quality_retrieval_icl.txt`` (copied as ``prompts/quality_retrieval_icl.txt``)
with contexts ``"*Context {i}*\\n{chunk}\\n\\n"``.

Open choices (not in the thesis), all configurable:

* grid ties are broken by grid order (first configuration reached, iterating chunk size, k, order,
  temperature in the configured order);
* Oracle RAG (Table 2.4) puts the whole article, with the same metadata prefix, as the single context; its
  temperature is tuned on validation like the other hyperparameters;
* Recall@8 is computed on the top 8 reranked chunks (Table 2.4 caption) of the test questions for the
  selected chunk size, and per chunk size on all evaluated questions;
* the validation questions scored at the selected configuration are reused to report accuracy over
  validation + test (the 4,609 questions of the thesis, D-EG-7) without re-sampling them.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import write_jsonl
from csia.core.eval import bootstrap_ci
from csia.core.infer import Generator
from csia.core.llm import CostEstimate, PriceTable, estimate_tokens
from csia.entigraph.data.schema import Article, Corpus, Question
from csia.entigraph.eval.closed_book_qa import QAEvalConfig, QAEvalResult, QuestionResult, evaluate_prompts
from csia.entigraph.eval.retrieval import (
    Chunk,
    ChunkOrder,
    Embedder,
    FlatL2Index,
    HashEmbedder,
    LexicalReranker,
    Reranker,
    ScoredChunk,
    chunk_articles,
    chunks_fingerprint,
    metadata_prefix,
    rerank_order,
    select_chunks,
)
from csia.entigraph.prompts import load_prompt

log = logging.getLogger(__name__)

RAG_TEMPLATE_FILE = "quality_retrieval_icl.txt"  # official utils/prompts/quality_retrieval_icl.txt


# --------------------------------------------------------------------------- configuration
def _default_orders() -> list[ChunkOrder]:
    return ["best_first", "best_last"]  # Ap. A.4.3


class EmbedderConfig(StrictModel):
    kind: Literal["openai", "sentence_transformers", "hash"] = "openai"
    model: str = "text-embedding-3-large"  # §2.6, Ap. A.4.1
    batch_size: int = Field(default=256, gt=0)
    dimensions: int | None = Field(default=None, gt=0)  # openai only (None = model default, 3072)
    dim: int = Field(default=256, gt=0)  # hash embedder only
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str | None = None
    device: str | None = None  # sentence-transformers only


class RerankerConfig(StrictModel):
    kind: Literal["cohere", "cross_encoder", "lexical"] = "cohere"
    model: str = "rerank-english-v3.0"  # §2.6, Ap. A.4.2
    api_key_env: str = "CO_API_KEY"
    max_retries: int = Field(default=8, ge=0)
    batch_size: int = Field(default=32, gt=0)  # cross-encoder only
    device: str | None = None


class RAGConfig(StrictModel):
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    retrieve_k: int = Field(default=128, gt=0)  # Ap. A.4.3: K = 128
    chunk_overlap: int = Field(default=0, ge=0)  # Ap. A.4.1: non-overlapping chunks
    chunk_sizes: list[int] = Field(default_factory=lambda: [256, 512, 1024], min_length=1)  # Ap. A.4.3
    top_ks: list[int] = Field(default_factory=lambda: [1, 2, 4, 8, 16], min_length=1)  # Ap. A.4.3
    orders: list[ChunkOrder] = Field(default_factory=_default_orders, min_length=1)  # Ap. A.4.3
    temperatures: list[float] = Field(default_factory=lambda: [0.1, 0.3, 0.5, 0.7], min_length=1)  # Ap. A.4.3
    recall_k: int = Field(default=8, gt=0)  # Table 2.4: Recall@8
    oracle: bool = False  # Table 2.4: Oracle RAG (whole article in context)
    oracle_temperatures: list[float] | None = None  # None = ``temperatures``
    cache_dir: str | None = "./cache/rag"  # embeddings (API embedders) and rerank results
    template_file: str = RAG_TEMPLATE_FILE
    # Sampling/scoring protocol of the closed-book evaluation (Ap. A.4.2 -> A.7.1): 64 samples, same filter.
    # ``temperature`` is overridden by the grid; ``split`` is ignored (validation tunes, test reports);
    # ``max_questions`` caps each split (smoke runs).
    qa: QAEvalConfig = Field(default_factory=QAEvalConfig)


# --------------------------------------------------------------------------- prompt formatting
def rag_query(article: Article, q: Question) -> str:
    """Retrieval query: official ``prompt(add_document_context=True, add_thought_process=False,
    sep_after_question='\\n\\n')`` (Ap. A.4.2: contextualised question with its answer choices)."""
    return f"### Question\n{article.contextualized(q)}\n\n### Choices\n{q.formatted_choices()}"


def rag_question_block(article: Article, q: Question) -> str:
    """Question block of the RAG prompt: official ``prompt(..., add_thought_process=True,
    sep_after_question='\\n\\n')``, which inserts an extra ``\\n`` before the thought-process header."""
    return rag_query(article, q) + "\n### Thought Process and Answer\nThought process:"


def format_contexts(chunks: Sequence[str]) -> str:
    """Official ``format_retrieval_icl_prompt``: ``"*Context {i}*\\n{chunk}\\n\\n"`` for i = 1..k."""
    return "".join(f"*Context {i + 1}*\n{c}\n\n" for i, c in enumerate(chunks))


def build_rag_prompt(template: str, article: Article, q: Question, chunks: Sequence[str]) -> str:
    """Contexts first, then the question (Ap. A.4.2)."""
    return template.format(
        k_icl_retrieval_chunks=len(chunks),
        contexts=format_contexts(chunks),
        formatted_question_and_choices=rag_question_block(article, q),
    )


def oracle_context(article: Article) -> str:
    """Oracle RAG (Table 2.4): the entire relevant document, with the same metadata prefix as the chunks."""
    return metadata_prefix(article) + article.text


# --------------------------------------------------------------------------- component factories
def build_embedder(cfg: EmbedderConfig, cache_dir: str | Path | None = None) -> Embedder:
    from csia.entigraph.eval.retrieval import OpenAIEmbedder, SentenceTransformerEmbedder

    emb_cache = Path(cache_dir) / "embeddings" if cache_dir else None
    if cfg.kind == "hash":
        return HashEmbedder(dim=cfg.dim)
    if cfg.kind == "sentence_transformers":
        return SentenceTransformerEmbedder(
            cfg.model, batch_size=cfg.batch_size, cache_dir=emb_cache, device=cfg.device
        )
    return OpenAIEmbedder(
        cfg.model,
        batch_size=cfg.batch_size,
        cache_dir=emb_cache,
        api_key_env=cfg.api_key_env,
        base_url=cfg.base_url,
        dimensions=cfg.dimensions,
    )


def build_reranker(cfg: RerankerConfig) -> Reranker:
    from csia.entigraph.eval.retrieval import CohereReranker, CrossEncoderReranker

    if cfg.kind == "lexical":
        return LexicalReranker()
    if cfg.kind == "cross_encoder":
        return CrossEncoderReranker(cfg.model, batch_size=cfg.batch_size, device=cfg.device)
    return CohereReranker(cfg.model, api_key_env=cfg.api_key_env, max_retries=cfg.max_retries)


# --------------------------------------------------------------------------- retrieval store
@dataclass
class ChunkSizeIndex:
    chunk_size: int
    chunks: list[Chunk]
    ranked: dict[str, list[ScoredChunk]]  # question uid -> K retrieved chunks (retrieval order) with scores


class RetrievalStore:
    """Embeds each chunk size once and reranks the ``K`` retrieved chunks of every query once.

    Rerank results are persisted (when ``cache_dir`` is set) per (embedder, reranker, chunk size, K, overlap)
    keyed by query text, like the official ``rerank_cache``; a fingerprint of the chunk list invalidates
    the file when the corpus or the splitter changes.
    """

    def __init__(
        self,
        articles: Sequence[Article],
        embedder: Embedder,
        reranker: Reranker,
        *,
        retrieve_k: int = 128,
        chunk_overlap: int = 0,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.articles = list(articles)
        self.embedder = embedder
        self.reranker = reranker
        self.retrieve_k = retrieve_k
        self.chunk_overlap = chunk_overlap
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._indices: dict[int, ChunkSizeIndex] = {}
        self._faiss: dict[int, FlatL2Index] = {}
        self._query_vectors: dict[str, Any] = {}
        self.rerank_calls = 0

    def _cache_path(self, chunk_size: int) -> Path | None:
        if self.cache_dir is None:
            return None
        safe = "".join(
            c if c.isalnum() or c in "-_." else "_" for c in f"{self.embedder.name}--{self.reranker.name}"
        )
        return (
            self.cache_dir
            / "rerank"
            / f"{safe}--cs{chunk_size}-ov{self.chunk_overlap}-K{self.retrieve_k}.json"
        )

    def _embed_queries(self, queries: Sequence[str]) -> None:
        todo = [t for t in dict.fromkeys(queries) if t not in self._query_vectors]
        if todo:
            vecs = self.embedder.embed_queries(todo)
            self._query_vectors.update(zip(todo, vecs, strict=True))

    def index(self, chunk_size: int, pairs: Sequence[tuple[Article, Question]]) -> ChunkSizeIndex:
        """Retrieve and rerank for every (article, question) in ``pairs`` at this chunk size (cached)."""
        cur = self._indices.get(chunk_size)
        needed = [(a, q) for a, q in pairs if cur is None or q.uid not in cur.ranked]
        if cur is not None and not needed:
            return cur
        chunks = (
            cur.chunks if cur is not None else chunk_articles(self.articles, chunk_size, self.chunk_overlap)
        )
        if not chunks:
            raise ValueError("no chunks to index (empty corpus?)")
        fingerprint = chunks_fingerprint(chunks)
        path = self._cache_path(chunk_size)
        disk: dict[str, list[list[float]]] = {}
        if path is not None and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("fingerprint") == fingerprint:
                disk = data["queries"]
            else:
                log.info("rerank cache %s is stale (different chunks); recomputing", path)
        ranked = dict(cur.ranked) if cur is not None else {}
        queries = {q.uid: rag_query(a, q) for a, q in needed}
        missing = [uid for uid, text in queries.items() if text not in disk]
        if missing:
            self._embed_queries([queries[u] for u in missing])
            log.info(
                "chunk_size=%d: embedding %d chunks, reranking %d queries",
                chunk_size,
                len(chunks),
                len(missing),
            )
            if chunk_size not in self._faiss:
                self._faiss[chunk_size] = FlatL2Index(self.embedder.embed_documents([c.text for c in chunks]))
            hits = self._faiss[chunk_size].search(
                np.stack([self._query_vectors[queries[u]] for u in missing]), self.retrieve_k
            )

            def save() -> None:
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    payload = {"fingerprint": fingerprint, "chunk_size": chunk_size, "queries": disk}
                    tmp = path.with_suffix(".part")
                    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(path)

            for n, (uid, retrieved) in enumerate(zip(missing, hits, strict=True), start=1):
                scores = self.reranker.score(queries[uid], [chunks[i].text for i, _ in retrieved])
                self.rerank_calls += 1
                disk[queries[uid]] = [[i, d, s] for (i, d), s in zip(retrieved, scores, strict=True)]
                if n % 200 == 0:  # checkpoint paid rerank calls
                    save()
            save()
        for uid, text in queries.items():
            ranked[uid] = [ScoredChunk(int(i), float(d), float(s)) for i, d, s in disk[text]]
        out = ChunkSizeIndex(chunk_size, chunks, ranked)
        self._indices[chunk_size] = out
        return out


def recall_at_k(idx: ChunkSizeIndex, pairs: Sequence[tuple[Article, Question]], k: int = 8) -> float:
    """Fraction of questions whose source article appears among the top-``k`` reranked chunks (Table 2.4)."""
    if not pairs:
        return float("nan")
    hits = 0
    for a, q in pairs:
        top = rerank_order(idx.ranked[q.uid])[:k]
        hits += any(idx.chunks[c.chunk].article_uid == a.uid for c in top)
    return hits / len(pairs)


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class RAGSetting:
    chunk_size: int | None  # None for Oracle RAG
    top_k: int
    order: ChunkOrder
    temperature: float

    @property
    def slug(self) -> str:
        cs = "oracle" if self.chunk_size is None else f"cs{self.chunk_size}"
        return f"{cs}-k{self.top_k}-{self.order}-t{self.temperature:g}"


@dataclass
class GridPoint:
    setting: RAGSetting
    accuracy: float
    parse_error_rate: float
    no_valid_rate: float
    n_questions: int

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self.setting), **{k: v for k, v in asdict(self).items() if k != "setting"}}


@dataclass
class RAGResult:
    best: RAGSetting
    validation_accuracy: float
    grid: list[GridPoint]
    test: QAEvalResult
    all_accuracy: float  # validation + test at the selected setting (comparable with the thesis, D-EG-7)
    all_ci: tuple[float, float]
    n_all: int
    recall_at_k: float  # test questions, selected chunk size
    recall_k: int
    recall_by_chunk_size: dict[int, float]  # all evaluated questions
    oracle_best: RAGSetting | None = None
    oracle_validation_accuracy: float | None = None
    oracle_grid: list[GridPoint] = field(default_factory=list)
    oracle_test: QAEvalResult | None = None

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "best": asdict(self.best),
            "validation_accuracy": self.validation_accuracy,
            "test": self.test.summary(),
            "all_accuracy": self.all_accuracy,
            "all_ci": list(self.all_ci),
            "n_all": self.n_all,
            f"recall_at_{self.recall_k}": self.recall_at_k,
            "recall_by_chunk_size": {str(k): v for k, v in self.recall_by_chunk_size.items()},
            "grid_size": len(self.grid),
        }
        if self.oracle_test is not None and self.oracle_best is not None:
            out["oracle"] = {
                "best": asdict(self.oracle_best),
                "validation_accuracy": self.oracle_validation_accuracy,
                "test": self.oracle_test.summary(),
            }
        return out


def _accuracy_key(p: GridPoint) -> float:
    return -math.inf if math.isnan(p.accuracy) else p.accuracy


def best_grid_point(grid: Sequence[GridPoint]) -> GridPoint:
    """Highest validation accuracy; ties go to the earliest point in grid order (``max`` is first-wins)."""
    if not grid:
        raise ValueError("empty grid")
    return max(grid, key=_accuracy_key)


# --------------------------------------------------------------------------- evaluation
def _split_pairs(
    corpus: Corpus, validation_fraction: float, split_seed: int, max_questions: int | None
) -> tuple[list[tuple[Article, Question]], list[tuple[Article, Question]]]:
    val_uids, test_uids = corpus.split_questions(validation_fraction, split_seed)  # DECISIONS D-EG-7
    pairs = corpus.questions()
    val = [(a, q) for a, q in pairs if q.uid in val_uids]
    test = [(a, q) for a, q in pairs if q.uid in test_uids]
    if max_questions is not None:
        val, test = val[:max_questions], test[:max_questions]
    return val, test


def _score(
    generator: Generator,
    items: Sequence[tuple[Question, str]],
    qa: QAEvalConfig,
    temperature: float,
    out_path: Path | None,
) -> QAEvalResult:
    cfg = qa.model_copy(update={"temperature": temperature})
    return evaluate_prompts(generator, items, cfg, out_path=out_path)


def _rag_items(
    template: str, idx: ChunkSizeIndex, pairs: Sequence[tuple[Article, Question]], k: int, order: ChunkOrder
) -> list[tuple[Question, str]]:
    items = []
    for a, q in pairs:
        chosen = select_chunks(idx.ranked[q.uid], k, order)
        items.append((q, build_rag_prompt(template, a, q, [idx.chunks[c.chunk].text for c in chosen])))
    return items


def _oracle_items(template: str, pairs: Sequence[tuple[Article, Question]]) -> list[tuple[Question, str]]:
    return [(q, build_rag_prompt(template, a, q, [oracle_context(a)])) for a, q in pairs]


def _point(setting: RAGSetting, res: QAEvalResult) -> GridPoint:
    return GridPoint(setting, res.accuracy, res.parse_error_rate, res.no_valid_rate, res.n_questions)


def _combined(
    val: QAEvalResult, test: QAEvalResult, qa: QAEvalConfig
) -> tuple[float, tuple[float, float], int]:
    rows: list[QuestionResult] = [*val.questions, *test.questions]
    if not rows:
        return float("nan"), (float("nan"), float("nan")), 0
    ci = bootstrap_ci(
        [1.0 if r.correct else 0.0 for r in rows], n_resamples=qa.bootstrap_resamples, seed=qa.seed
    )
    return ci.estimate, (ci.low, ci.high), len(rows)


def run_rag_eval(
    generator: Generator,
    corpus: Corpus,
    cfg: RAGConfig,
    out_dir: str | Path,
    validation_fraction: float = 0.1,
    split_seed: int = 0,
    *,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    template: str | None = None,
) -> RAGResult:
    """Grid search on validation, then test at the best setting (Ap. A.4.3). Writes, under ``out_dir``:
    ``grid/<setting>.jsonl`` (per-question results), ``rag_grid.jsonl``, ``test.jsonl`` and ``rag_result.json``
    (plus ``oracle_*`` files when ``cfg.oracle``)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    template = template if template is not None else load_prompt(cfg.template_file)
    val, test = _split_pairs(corpus, validation_fraction, split_seed, cfg.qa.max_questions)
    if not val:
        raise ValueError("the validation split is empty: increase validation_fraction (D-EG-7)")
    if not test:
        raise ValueError("the test split is empty")
    store = RetrievalStore(
        corpus.articles,
        embedder if embedder is not None else build_embedder(cfg.embedder, cfg.cache_dir),
        reranker if reranker is not None else build_reranker(cfg.reranker),
        retrieve_k=cfg.retrieve_k,
        chunk_overlap=cfg.chunk_overlap,
        cache_dir=cfg.cache_dir,
    )
    evaluated = [*val, *test]

    grid: list[GridPoint] = []
    val_results: dict[RAGSetting, QAEvalResult] = {}
    recall_by_cs: dict[int, float] = {}
    for cs in cfg.chunk_sizes:
        idx = store.index(cs, evaluated)
        recall_by_cs[cs] = recall_at_k(idx, evaluated, cfg.recall_k)
        for k in cfg.top_ks:
            for order in cfg.orders:
                items = _rag_items(template, idx, val, k, order)
                for temp in cfg.temperatures:
                    setting = RAGSetting(cs, k, order, temp)
                    res = _score(generator, items, cfg.qa, temp, out / "grid" / f"{setting.slug}.jsonl")
                    val_results[setting] = res
                    grid.append(_point(setting, res))
                    log.info("RAG validation %s: acc=%.4f", setting.slug, res.accuracy)
    write_jsonl(out / "rag_grid.jsonl", (p.to_json() for p in grid))

    best_point = best_grid_point(grid)
    best = best_point.setting
    assert best.chunk_size is not None
    best_idx = store.index(best.chunk_size, evaluated)
    test_res = _score(
        generator,
        _rag_items(template, best_idx, test, best.top_k, best.order),
        cfg.qa,
        best.temperature,
        out / "test.jsonl",
    )
    all_acc, all_ci, n_all = _combined(val_results[best], test_res, cfg.qa)
    result = RAGResult(
        best=best,
        validation_accuracy=best_point.accuracy,
        grid=grid,
        test=test_res,
        all_accuracy=all_acc,
        all_ci=all_ci,
        n_all=n_all,
        recall_at_k=recall_at_k(best_idx, test, cfg.recall_k),
        recall_k=cfg.recall_k,
        recall_by_chunk_size=recall_by_cs,
    )

    if cfg.oracle:
        o_items = _oracle_items(template, val)
        o_grid: list[GridPoint] = []
        for temp in cfg.oracle_temperatures or cfg.temperatures:
            setting = RAGSetting(None, 1, "best_first", temp)
            res = _score(generator, o_items, cfg.qa, temp, out / "grid" / f"{setting.slug}.jsonl")
            o_grid.append(_point(setting, res))
        o_best = best_grid_point(o_grid)
        result.oracle_grid = o_grid
        result.oracle_best = o_best.setting
        result.oracle_validation_accuracy = o_best.accuracy
        result.oracle_test = _score(
            generator,
            _oracle_items(template, test),
            cfg.qa,
            o_best.setting.temperature,
            out / "oracle_test.jsonl",
        )
        write_jsonl(out / "oracle_grid.jsonl", (p.to_json() for p in o_grid))

    (out / "rag_result.json").write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- cost estimate (--dry-run)
def estimate_rag_cost_breakdown(
    corpus: Corpus,
    cfg: RAGConfig,
    *,
    prices: PriceTable | None = None,
    rerank_usd_per_search: float | None = None,
    validation_fraction: float = 0.1,
    split_seed: int = 0,
) -> dict[str, CostEstimate]:
    """API usage of the retrieval side (the LM runs locally): document + query embeddings and reranks.

    Embedding tokens are estimated from characters (~4 chars/token) of the actual chunks; the embedding price
    comes from ``prices`` (``input_per_mtok`` of the embedding model), else ``usd`` is ``None``. Cohere bills
    rerank per *search unit* (one query with up to 100 documents), so ``K = 128`` costs two units per query
    and chunk size; pass ``rerank_usd_per_search`` to price them. Cached results are not subtracted.
    """
    prices = prices or PriceTable()
    val, test = _split_pairs(corpus, validation_fraction, split_seed, cfg.qa.max_questions)
    queries = [rag_query(a, q) for a, q in [*val, *test]]
    q_tokens = sum(estimate_tokens(t) for t in queries)
    n_docs = doc_tokens = rerank_tokens = rerank_units = 0
    for cs in cfg.chunk_sizes:
        chunks = chunk_articles(corpus.articles, cs, cfg.chunk_overlap)
        chunk_tokens = sum(estimate_tokens(c.text) for c in chunks)
        n_docs += len(chunks)
        doc_tokens += chunk_tokens
        k_eff = min(cfg.retrieve_k, len(chunks))
        rerank_units += len(queries) * math.ceil(k_eff / 100)
        rerank_tokens += q_tokens + len(queries) * round(k_eff * chunk_tokens / max(1, len(chunks)))
    out: dict[str, CostEstimate] = {}
    if cfg.embedder.kind == "openai":
        price = prices.get(cfg.embedder.model)
        tokens = doc_tokens + q_tokens
        usd = None if price is None else tokens * price.input_per_mtok / 1e6
        out["embeddings"] = CostEstimate(
            math.ceil((n_docs + len(queries)) / cfg.embedder.batch_size), tokens, 0, usd
        )
    else:
        out["embeddings"] = CostEstimate(0, 0, 0, 0.0)
    if cfg.reranker.kind == "cohere":
        usd = None if rerank_usd_per_search is None else rerank_units * rerank_usd_per_search
        out["rerank"] = CostEstimate(len(queries) * len(cfg.chunk_sizes), rerank_tokens, 0, usd)
    else:
        out["rerank"] = CostEstimate(0, 0, 0, 0.0)
    return out


def estimate_rag_cost(
    corpus: Corpus,
    cfg: RAGConfig,
    *,
    prices: PriceTable | None = None,
    rerank_usd_per_search: float | None = None,
    validation_fraction: float = 0.1,
    split_seed: int = 0,
) -> CostEstimate:
    parts = estimate_rag_cost_breakdown(
        corpus,
        cfg,
        prices=prices,
        rerank_usd_per_search=rerank_usd_per_search,
        validation_fraction=validation_fraction,
        split_seed=split_seed,
    )
    total = CostEstimate(usd=0.0)
    for part in parts.values():
        total = total + part
    return total
