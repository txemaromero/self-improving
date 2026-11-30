"""Retrieval building blocks for open-book RAG (§2.6, Ap. A.4): chunking, embeddings, FAISS, reranking.

Everything follows the official implementation (github.com/ZitongYang/Synthetic_Continued_Pretraining,
``inference/retrieval.py``, Apache-2.0; see NOTICE):

* **Chunking** (Ap. A.4.1): LangChain's ``RecursiveCharacterTextSplitter`` (Chase, 2022) with its default
  separators ``["\\n\\n", "\\n", " ", ""]``, ``chunk_size`` in characters and ``chunk_overlap=0``. The
  official code pins ``langchain_text_splitters==0.2.0``; :func:`recursive_split` re-implements that
  version's algorithm (``_split_text`` + ``TextSplitter._merge_splits``, ``keep_separator=True``,
  ``strip_whitespace=True``, ``length_function=len``) without the dependency.
* **Metadata** (Ap. A.4.1): every chunk is prefixed with
  ``"Title: {title}\\nAuthor: {author}\\nYear Written: {year}\\n\\n"`` (official
  ``get_metadata_prefix_for_quality_document``); the prefixed chunk is what is embedded, reranked and placed
  in context.
* **Index** (Ap. A.4.2): FAISS with Euclidean distance; ``IndexFlatL2`` is what LangChain's
  ``FAISS.from_texts`` builds by default.
* **Embedders / rerankers**: OpenAI ``text-embedding-3-large`` and Cohere ``rerank-english-v3.0`` (§2.6) or
  local alternatives: sentence-transformers bi-/cross-encoders (extra ``[rag]``) and the
  deterministic :class:`HashEmbedder` / :class:`LexicalReranker` for ``smoke`` runs and tests.

Paid clients refuse to be constructed while ``CSIA_FORBID_REAL_LLM`` is set (the test suite sets it), like
:func:`csia.core.llm.build_backend`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
import os
import re
import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from csia.core.llm import FORBID_REAL_LLM_ENV, RealLLMForbidden
from csia.entigraph.data.schema import Article, format_name

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float32]
ChunkOrder = Literal["best_first", "best_last"]

# --------------------------------------------------------------------------- chunking (Ap. A.4.1)
#: LangChain ``RecursiveCharacterTextSplitter`` default separators (paragraph, line, word, character).
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", " ", "")


def _split_keeping_separator(text: str, separator: str, keep_separator: bool) -> list[str]:
    """LangChain ``_split_text_with_regex`` for a literal separator (separator kept at the split start)."""
    if separator:
        pattern = re.escape(separator)
        if keep_separator:
            parts = re.split(f"({pattern})", text)
            splits = [parts[i] + parts[i + 1] for i in range(1, len(parts), 2)]
            if len(parts) % 2 == 0:
                splits += parts[-1:]
            splits = [parts[0], *splits]
        else:
            splits = re.split(pattern, text)
    else:
        splits = list(text)
    return [s for s in splits if s != ""]


def _join(docs: Sequence[str], separator: str, strip_whitespace: bool) -> str | None:
    text = separator.join(docs)
    if strip_whitespace:
        text = text.strip()
    return text or None


def _merge_splits(
    splits: Iterable[str],
    separator: str,
    chunk_size: int,
    chunk_overlap: int,
    length: Callable[[str], int],
    strip_whitespace: bool,
) -> list[str]:
    """LangChain ``TextSplitter._merge_splits`` (greedy packing of small splits into chunks)."""
    sep_len = length(separator)
    docs: list[str] = []
    current: list[str] = []
    total = 0
    for d in splits:
        n = length(d)
        if total + n + (sep_len if current else 0) > chunk_size:
            if total > chunk_size:
                log.debug("created a chunk of size %d > chunk_size %d", total, chunk_size)
            if current:
                doc = _join(current, separator, strip_whitespace)
                if doc is not None:
                    docs.append(doc)
                # Pop from the front while above the overlap budget or while the next split does not fit.
                while total > chunk_overlap or (
                    total + n + (sep_len if current else 0) > chunk_size and total > 0
                ):
                    total -= length(current[0]) + (sep_len if len(current) > 1 else 0)
                    current = current[1:]
        current.append(d)
        total += n + (sep_len if len(current) > 1 else 0)
    doc = _join(current, separator, strip_whitespace)
    if doc is not None:
        docs.append(doc)
    return docs


def recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int = 0,
    *,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
    keep_separator: bool = True,
    strip_whitespace: bool = True,
    length: Callable[[str], int] = len,
) -> list[str]:
    """``RecursiveCharacterTextSplitter(chunk_size, chunk_overlap).split_text(text)`` (langchain 0.2.0).

    Split on the first separator present in ``text``; pieces shorter than ``chunk_size`` are greedily merged,
    longer ones are split recursively with the remaining separators. Separators stay attached to the start
    of the following piece and chunk ends are stripped, so with the default separators every chunk is at most
    ``chunk_size`` characters and the chunks tile ``text`` in order up to whitespace at chunk boundaries.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap > chunk_size:
        raise ValueError(f"chunk_overlap ({chunk_overlap}) larger than chunk_size ({chunk_size})")

    def split(t: str, seps: Sequence[str]) -> list[str]:
        final: list[str] = []
        separator = seps[-1]
        rest: Sequence[str] = ()
        for i, s in enumerate(seps):
            if s == "":
                separator = s
                break
            if s in t:
                separator = s
                rest = seps[i + 1 :]
                break
        pieces = _split_keeping_separator(t, separator, keep_separator)
        merge_sep = "" if keep_separator else separator
        good: list[str] = []
        for piece in pieces:
            if length(piece) < chunk_size:
                good.append(piece)
                continue
            if good:
                final.extend(
                    _merge_splits(good, merge_sep, chunk_size, chunk_overlap, length, strip_whitespace)
                )
                good = []
            if not rest:
                final.append(piece)
            else:
                final.extend(split(piece, rest))
        if good:
            final.extend(_merge_splits(good, merge_sep, chunk_size, chunk_overlap, length, strip_whitespace))
        return final

    return split(text, list(separators))


def metadata_prefix(article: Article) -> str:
    """Official ``get_metadata_prefix_for_quality_document`` (Ap. A.4.1: title, author, year prepended)."""
    return f"Title: {article.title}\nAuthor: {format_name(article.author)}\nYear Written: {article.year}\n\n"


@dataclass(frozen=True)
class Chunk:
    text: str  # metadata prefix + chunk of the article text
    article_index: int  # position in the list of indexed articles
    article_uid: str


def chunk_articles(articles: Sequence[Article], chunk_size: int, chunk_overlap: int = 0) -> list[Chunk]:
    """Split every article's text and prefix each chunk with its metadata (official
    ``split_langchain_documents``). Articles identical in (text, title, year, author) are indexed once, as the
    official ``drop_duplicates``."""
    out: list[Chunk] = []
    seen: set[tuple[str, str, str, str]] = set()
    for i, art in enumerate(articles):
        key = (art.text, art.title, art.year, art.author)
        if key in seen:
            continue
        seen.add(key)
        prefix = metadata_prefix(art)
        out.extend(
            Chunk(prefix + piece, i, art.uid)
            for piece in recursive_split(art.text, chunk_size, chunk_overlap)
        )
    return out


def chunks_fingerprint(chunks: Sequence[Chunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.article_uid.encode("utf-8"))
        h.update(b"\x1f")
        h.update(c.text.encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()


# --------------------------------------------------------------------------- embeddings
@runtime_checkable
class Embedder(Protocol):
    """Maps texts to dense vectors (rows of a float32 matrix)."""

    @property
    def name(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> FloatArray: ...

    def embed_queries(self, texts: Sequence[str]) -> FloatArray: ...


class EmbeddingCache:
    """On-disk cache ``sha256(model, text) -> float32 vector`` (SQLite, one file)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")
        self._conn.commit()

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(json.dumps([model, text], ensure_ascii=False).encode("utf-8")).hexdigest()

    def get_many(self, keys: Sequence[str]) -> dict[str, FloatArray]:
        out: dict[str, FloatArray] = {}
        for start in range(0, len(keys), 500):
            batch = list(keys[start : start + 500])
            marks = ",".join("?" * len(batch))
            for k, blob in self._conn.execute(f"SELECT key, vec FROM emb WHERE key IN ({marks})", batch):
                out[str(k)] = np.frombuffer(blob, dtype=np.float32).copy()
        return out

    def put_many(self, items: Iterable[tuple[str, FloatArray]]) -> None:
        rows = [(k, np.asarray(v, dtype=np.float32).tobytes()) for k, v in items]
        self._conn.executemany("INSERT OR REPLACE INTO emb (key, vec) VALUES (?, ?)", rows)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class CachingEmbedder(ABC):
    """Base for embedders whose vectors are worth caching (API calls, large models).

    Documents and queries are embedded identically (as the official code, which embeds queries with
    ``embed_documents``), so one cache serves both.
    """

    model: str
    batch_size: int = 256
    cache: EmbeddingCache | None = None

    @property
    def name(self) -> str:
        return self.model

    @abstractmethod
    def _embed_uncached(self, texts: Sequence[str]) -> FloatArray: ...

    def _embed(self, texts: Sequence[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        keys = [EmbeddingCache.key(self.name, t) for t in texts]
        found = self.cache.get_many(sorted(set(keys))) if self.cache is not None else {}
        missing = sorted({k: i for i, k in enumerate(keys) if k not in found}.items(), key=lambda kv: kv[1])
        todo = [texts[i] for _, i in missing]
        for start in range(0, len(todo), self.batch_size):
            batch_keys = [k for k, _ in missing[start : start + self.batch_size]]
            vecs = self._embed_uncached(todo[start : start + self.batch_size])
            new = dict(zip(batch_keys, (np.asarray(v, dtype=np.float32) for v in vecs), strict=True))
            found.update(new)
            if self.cache is not None:
                self.cache.put_many(new.items())
        return np.stack([found[k] for k in keys]).astype(np.float32)

    def embed_documents(self, texts: Sequence[str]) -> FloatArray:
        return self._embed(texts)

    def embed_queries(self, texts: Sequence[str]) -> FloatArray:
        return self._embed(texts)


def _guard_paid(what: str) -> None:
    if os.environ.get(FORBID_REAL_LLM_ENV):
        raise RealLLMForbidden(
            f"{what} requested while {FORBID_REAL_LLM_ENV} is set (tests never call real APIs)"
        )


class OpenAIEmbedder(CachingEmbedder):
    """OpenAI embeddings API; ``text-embedding-3-large`` in the thesis (§2.6, Ap. A.4.1)."""

    def __init__(
        self,
        model: str = "text-embedding-3-large",  # §2.6
        *,
        batch_size: int = 256,
        cache_dir: str | Path | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
        dimensions: int | None = None,
        timeout_s: float = 600.0,
        max_retries: int = 10,
    ) -> None:
        _guard_paid(f"OpenAI embeddings ({model})")
        import openai

        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"environment variable {api_key_env} is not set")
        self.model = model
        self.batch_size = batch_size
        self.dimensions = dimensions
        self._client = openai.OpenAI(
            api_key=key, base_url=base_url, timeout=timeout_s, max_retries=max_retries
        )
        self.cache = EmbeddingCache(Path(cache_dir) / "embeddings.sqlite") if cache_dir else None

    @property
    def name(self) -> str:
        return f"openai:{self.model}" + (f":d{self.dimensions}" if self.dimensions else "")

    def _embed_uncached(self, texts: Sequence[str]) -> FloatArray:
        kwargs: dict[str, Any] = {"dimensions": self.dimensions} if self.dimensions else {}
        resp = self._client.embeddings.create(model=self.model, input=list(texts), **kwargs)
        rows = sorted(resp.data, key=lambda d: d.index)
        return np.asarray([r.embedding for r in rows], dtype=np.float32)


class SentenceTransformerEmbedder(CachingEmbedder):
    """Local bi-encoder (``sentence-transformers``, extra ``[rag]``), imported lazily."""

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        batch_size: int = 64,
        cache_dir: str | Path | None = None,
        device: str | None = None,
        normalize: bool = True,
    ) -> None:
        try:
            st = importlib.import_module("sentence_transformers")
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise ImportError(
                "SentenceTransformerEmbedder needs the [rag] extra (sentence-transformers)"
            ) from exc
        self.model = model
        self.batch_size = batch_size
        self.normalize = normalize
        self._model = st.SentenceTransformer(model, device=device)
        self.cache = EmbeddingCache(Path(cache_dir) / "embeddings.sqlite") if cache_dir else None

    @property
    def name(self) -> str:
        return f"st:{self.model}"

    def _embed_uncached(self, texts: Sequence[str]) -> FloatArray:
        vecs = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)


_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class HashEmbedder:
    """Deterministic hashing-trick bag of words, L2-normalised (``smoke`` runs and tests; no model)."""

    def __init__(self, dim: int = 256, seed: int = 0) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.seed = seed

    @property
    def name(self) -> str:
        return f"hash:d{self.dim}:s{self.seed}"

    def _vector(self, text: str) -> FloatArray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in _words(text):
            h = int.from_bytes(hashlib.blake2b(f"{self.seed}\x1f{w}".encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 0 else v

    def embed_documents(self, texts: Sequence[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vector(t) for t in texts])

    def embed_queries(self, texts: Sequence[str]) -> FloatArray:
        return self.embed_documents(texts)


# --------------------------------------------------------------------------- FAISS (Ap. A.4.2)
class FlatL2Index:
    """Exact nearest neighbours under Euclidean distance (FAISS ``IndexFlatL2``)."""

    def __init__(self, vectors: FloatArray) -> None:
        import faiss

        x = np.ascontiguousarray(vectors, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("need a non-empty 2-D matrix of document vectors")
        self.size = int(x.shape[0])
        self._index = faiss.IndexFlatL2(int(x.shape[1]))
        self._index.add(x)

    def search(self, queries: FloatArray, k: int) -> list[list[tuple[int, float]]]:
        """Top-``k`` (chunk index, squared L2 distance) per query, nearest first."""
        q = np.ascontiguousarray(queries, dtype=np.float32)
        if q.shape[0] == 0:
            return []
        dist, idx = self._index.search(q, min(k, self.size))
        return [
            [(int(i), float(d)) for i, d in zip(row_i, row_d, strict=True) if i >= 0]
            for row_i, row_d in zip(idx, dist, strict=True)
        ]


# --------------------------------------------------------------------------- reranking (Ap. A.4.2)
@runtime_checkable
class Reranker(Protocol):
    """Relevance score of each document for a query (higher is better)."""

    @property
    def name(self) -> str: ...

    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class CohereReranker:
    """Cohere rerank API; ``rerank-english-v3.0`` in the thesis (§2.6, Ap. A.4.2). Extra ``[rag]``."""

    def __init__(
        self,
        model: str = "rerank-english-v3.0",  # §2.6
        *,
        api_key_env: str = "CO_API_KEY",
        max_retries: int = 8,
        retry_initial_s: float = 1.0,
        retry_max_s: float = 60.0,
    ) -> None:
        _guard_paid(f"Cohere rerank ({model})")
        try:
            cohere = importlib.import_module("cohere")
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise ImportError("CohereReranker needs the [rag] extra (cohere)") from exc
        key = os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(f"environment variable {api_key_env} is not set")
        self.model = model
        self.max_retries = max_retries
        self.retry_initial_s = retry_initial_s
        self.retry_max_s = retry_max_s
        self._client = (
            cohere.ClientV2(api_key=key) if hasattr(cohere, "ClientV2") else cohere.Client(api_key=key)
        )

    @property
    def name(self) -> str:
        return f"cohere:{self.model}"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        from tenacity import Retrying, stop_after_attempt, wait_exponential_jitter

        # As the official ``rerank_with_cohere``: top_n left unset, so every document comes back scored.
        for attempt in Retrying(
            stop=stop_after_attempt(self.max_retries + 1),
            wait=wait_exponential_jitter(initial=self.retry_initial_s, max=self.retry_max_s),
            reraise=True,
        ):
            with attempt:
                resp = self._client.rerank(model=self.model, query=query, documents=list(documents))
        scores = [math.nan] * len(documents)
        for r in resp.results:
            scores[int(r.index)] = float(r.relevance_score)
        if any(math.isnan(s) for s in scores):
            raise RuntimeError("Cohere rerank did not score every document")
        return scores


class CrossEncoderReranker:
    """Local cross-encoder (``sentence-transformers``, extra ``[rag]``), imported lazily."""

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        try:
            st = importlib.import_module("sentence_transformers")
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise ImportError("CrossEncoderReranker needs the [rag] extra (sentence-transformers)") from exc
        self.model = model
        self.batch_size = batch_size
        self._model = st.CrossEncoder(model, device=device)

    @property
    def name(self) -> str:
        return f"cross-encoder:{self.model}"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        out = self._model.predict([(query, d) for d in documents], batch_size=self.batch_size)
        return [float(s) for s in np.asarray(out).reshape(-1)]


_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "who",
        "with",
        "there",
        "only",
        "one",
        "correct",
        "choice",
        "context",
        "written",
        "question",
        "choices",
    ]
)


class LexicalReranker:
    """Deterministic token-overlap relevance (``smoke`` runs and tests; no model).

    score = |content words of query ∩ content words of document| / sqrt(|content words of document|).
    """

    @property
    def name(self) -> str:
        return "lexical"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        q = {w for w in _words(query) if w not in _STOPWORDS}
        out = []
        for d in documents:
            dw = {w for w in _words(d) if w not in _STOPWORDS}
            out.append(len(q & dw) / math.sqrt(len(dw)) if dw else 0.0)
        return out


# --------------------------------------------------------------------------- selection of reranked chunks
@dataclass(frozen=True)
class ScoredChunk:
    chunk: int  # index into the chunk list of the chunk size it was retrieved from
    distance: float  # FAISS squared L2 distance (lower is better)
    score: float  # reranker score (higher is better)


def rerank_order(retrieved: Sequence[ScoredChunk]) -> list[ScoredChunk]:
    """Retrieved chunks sorted by reranker score, best first; ties keep retrieval order (stable sort, as the
    official ``get_rerank_results_for_top_k``)."""
    return sorted(retrieved, key=lambda c: c.score, reverse=True)


def select_chunks(retrieved: Sequence[ScoredChunk], k: int, order: ChunkOrder) -> list[ScoredChunk]:
    """Top-``k`` reranked chunks in prompt order (Ap. A.4.2).

    ``best_first``: descending score. ``best_last``: descending, then reversed (official
    ``get_best_last_retrieved_chunks``, which reverses instead of sorting ascending because of ties).
    """
    top = rerank_order(retrieved)[:k]
    if order == "best_first":
        return sorted(top, key=lambda c: c.score, reverse=True)
    if order == "best_last":
        return sorted(top, key=lambda c: c.score, reverse=True)[::-1]
    raise ValueError(f"unknown chunk order {order!r}")
