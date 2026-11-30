"""Rule-based near-duplicate removal of candidate pairs (App. B.1.1, memoria.txt L4909-4910, L4938-4940).

    "The deduplication process first normalizes text by removing punctuation, converting to lowercase, and
    eliminating numbers, then tokenizes using SentencePiece. We then generate 'shingles' using 13-token
    sliding windows within d1. We discard training pairs if any shingle from d1 appears in d2."

* normalisation: :func:`csia.core.text.normalize` (it also applies NFKC, a small addition);
* tokenisation: SentencePiece. The thesis does not name the model, so by default a unigram model is trained
  offline on a uniform sample of D_pretrain (normalised the same way), or ``sentencepiece_model`` points to an
  existing ``.model``. The word tokenizer :func:`csia.core.text.word_tokenize` is used only when configured;
* rule: :func:`csia.core.text.has_shared_shingle` with k = 13. A document shorter than k tokens has no
  shingle, so it never triggers the rule.
"""

from __future__ import annotations

import io
import logging
import os
from collections import OrderedDict
from collections.abc import Hashable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from csia.core.text import has_shared_shingle, normalize, word_tokenize
from csia.sbp.pairing.config import DedupConfig
from csia.sbp.pairing.embed import corpus_size, iter_corpus
from csia.sbp.pairing.threshold import PairArrays

log = logging.getLogger(__name__)

SHINGLE_K = 13  # App. B.1.1 (L4939): "13-token sliding windows within d1"
SP_MODEL = "spm.model"


class ShingleTokenizer(Protocol):
    @property
    def name(self) -> str: ...

    def __call__(self, text: str) -> Sequence[Hashable]: ...


class TextSource(Protocol):
    def __getitem__(self, doc_id: int, /) -> str: ...


class SentencePieceTokenizer:
    """normalize -> SentencePiece piece ids."""

    def __init__(self, model_path: str | Path) -> None:
        import sentencepiece as spm

        self.path = Path(model_path)
        self._sp = spm.SentencePieceProcessor(model_file=str(self.path))

    @property
    def name(self) -> str:
        return f"sentencepiece:{self.path.name}:v{self._sp.get_piece_size()}"

    @property
    def vocab_size(self) -> int:
        return int(self._sp.get_piece_size())

    def __call__(self, text: str) -> list[int]:
        return list(self._sp.encode(normalize(text), out_type=int))

    def pieces(self, text: str) -> list[str]:
        return list(self._sp.encode(normalize(text), out_type=str))


class WordTokenizer:
    """normalize -> :func:`csia.core.text.word_tokenize` (only when ``dedup.tokenizer = words``)."""

    name = "words"

    def __call__(self, text: str) -> list[str]:
        return word_tokenize(normalize(text))


def training_sentences(texts: Iterable[str], words_per_sentence: int = 256) -> Iterator[str]:
    """Normalised text cut into word chunks (SentencePiece skips over-long "sentences")."""
    for text in texts:
        words = normalize(text).split()
        for i in range(0, len(words), words_per_sentence):
            yield " ".join(words[i : i + words_per_sentence])


def train_sentencepiece(
    texts: Iterable[str],
    out_path: str | Path,
    *,
    vocab_size: int = 32_000,
    model_type: str = "unigram",
    character_coverage: float = 0.9995,
    num_threads: int = 4,
) -> Path:
    """Train a SentencePiece model offline on normalised ``texts``; written atomically to ``out_path``.

    ``vocab_size`` is an upper bound (``hard_vocab_limit=False``), so a small corpus yields a smaller model.
    """
    import sentencepiece as spm

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=training_sentences(texts),
        model_writer=buf,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        hard_vocab_limit=False,
        num_threads=num_threads,
        max_sentence_length=1 << 16,
        minloglevel=2,
    )
    tmp = out.with_name(f"{out.name}.tmp-{os.getpid()}")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(out)
    return out


def sample_corpus_texts(corpus_dir: str | Path, n: int, seed: int = 0) -> list[str]:
    """Uniform sample (without replacement) of ``n`` document texts, in id order."""
    total = corpus_size(corpus_dir)
    if n >= total:
        return [t for _, t in iter_corpus(corpus_dir)]
    wanted = set(np.random.default_rng(seed).choice(total, size=n, replace=False).tolist())
    return [t for i, t in iter_corpus(corpus_dir) if i in wanted]


def build_shingle_tokenizer(
    cfg: DedupConfig, *, corpus_dir: str | Path | None = None, work_dir: str | Path | None = None
) -> ShingleTokenizer:
    """SentencePiece (given model, or trained on a sample of ``corpus_dir`` into ``work_dir``) or words."""
    if cfg.tokenizer == "words":
        return WordTokenizer()
    if cfg.sentencepiece_model:
        return SentencePieceTokenizer(cfg.sentencepiece_model)
    if corpus_dir is None or work_dir is None:
        raise ValueError("training a SentencePiece model needs corpus_dir and work_dir")
    path = Path(work_dir) / "dedup" / SP_MODEL
    if not path.exists():
        sample = sample_corpus_texts(corpus_dir, cfg.sp_sample_docs, cfg.seed)
        log.info(
            "training SentencePiece (%s, <= %d pieces) on %d documents",
            cfg.sp_model_type,
            cfg.sp_vocab_size,
            len(sample),
        )
        train_sentencepiece(
            sample,
            path,
            vocab_size=cfg.sp_vocab_size,
            model_type=cfg.sp_model_type,
            character_coverage=cfg.sp_character_coverage,
            num_threads=cfg.sp_num_threads,
        )
    return SentencePieceTokenizer(path)


def is_near_duplicate(text1: str, text2: str, tokenizer: ShingleTokenizer, k: int = SHINGLE_K) -> bool:
    """The App. B.1.1 rule: True if any k-token shingle of normalised ``text1`` (d1) appears in ``text2``."""
    return has_shared_shingle(tokenizer(text1), tokenizer(text2), k)


class NearDuplicateFilter:
    """Applies :func:`is_near_duplicate` to pairs of document ids, caching token sequences."""

    def __init__(
        self, tokenizer: ShingleTokenizer, texts: TextSource, *, k: int = SHINGLE_K, cache_size: int = 100_000
    ) -> None:
        self.tokenizer = tokenizer
        self.texts = texts
        self.k = k
        self.cache_size = cache_size
        self._cache: OrderedDict[int, Sequence[Hashable]] = OrderedDict()

    def tokens(self, doc_id: int) -> Sequence[Hashable]:
        hit = self._cache.get(doc_id)
        if hit is not None:
            self._cache.move_to_end(doc_id)
            return hit
        toks = self.tokenizer(self.texts[doc_id])
        if self.cache_size:
            self._cache[doc_id] = toks
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return toks

    def is_near_duplicate(self, d1: int, d2: int) -> bool:
        return has_shared_shingle(self.tokens(d1), self.tokens(d2), self.k)

    def duplicate_mask(self, pairs: PairArrays) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
        return np.fromiter(
            (self.is_near_duplicate(a, b) for a, b in zip(pairs.d1.tolist(), pairs.d2.tolist(), strict=True)),
            dtype=np.bool_,
            count=len(pairs),
        )

    def filter(self, pairs: PairArrays) -> tuple[PairArrays, np.ndarray[tuple[int], np.dtype[np.bool_]]]:
        """``(kept pairs, removed mask)``."""
        removed = self.duplicate_mask(pairs)
        return pairs.take(~removed), removed
