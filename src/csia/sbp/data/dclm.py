"""Building the document pool, D_pretrain, the oracle pool and a held-out set (§3.4.1–3.4.2).

Paper: ``Zyphra/dclm-dedup`` (DCLM-baseline deduplicated by Zyphra, ~769B tokens) → cleaning
(:mod:`csia.sbp.data.clean`) → documents ≤ 4,096 tokens (582M documents, 482B tokens). D_pretrain is
"sampled uniformly at random from the 582M documents pool": 10B tokens (12M documents) at 200B-scale and
50B tokens (60M documents) at 1T-scale. The oracle has "access to 200B unique tokens from our document pool"
(200B-scale) or all 482B (1T-scale).

Two passes, streaming-friendly:

1. :func:`build_pool` cleans raw documents into a sharded JSONL pool (no length filter yet: the 4,096-token
   limit is measured with the BPE that is trained on this pool, DECISIONS D-SBP-14);
2. :func:`split_pool` gives every pool document a seeded uniform key and walks the documents in key order:
   D_pretrain is the prefix that reaches its token target, the oracle pool the (longer) prefix that reaches
   the oracle target — so D_pretrain ⊂ oracle, a choice the thesis does not specify (D-SBP-14) — and the
   held-out set comes from the documents after the oracle prefix. Documents are written in pool order with
   dense ids ``0..N-1`` (the format :mod:`csia.sbp.pairing` expects).

``smoke`` uses a generated topical corpus (no download, DECISIONS D-ENV-2).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import ShardedJsonlWriter, read_sharded_jsonl
from csia.core.repro import derive_seed
from csia.sbp.data.clean import MAX_DOC_TOKENS, CleanConfig, clean_text

DCLM_DEDUP = "Zyphra/dclm-dedup"  # §3.4.1 (bibliography: Zyda-2)
D_PRETRAIN_200B_SCALE = 10_000_000_000  # §3.4.2: ‖D_pretrain‖ = 10B
D_PRETRAIN_1T_SCALE = 50_000_000_000  # §3.4.2: ‖D_pretrain‖ = 50B
POOL_TOKENS = 482_000_000_000  # §3.4.1: 582M documents, 482B tokens after filtering


class CorpusConfig(StrictModel):
    source: Literal["synthetic", "local", "hf"] = "synthetic"
    path: str | None = None  # local .jsonl ({"text": …}) file, or a directory of .txt / .jsonl files
    hf_id: str = DCLM_DEDUP
    max_pool_docs: int | None = Field(default=None, gt=0)  # stop reading the source after this many
    synthetic_docs: int = Field(default=600, gt=0)
    synthetic_topics: int = Field(default=20, gt=0)
    clean: CleanConfig = Field(default_factory=CleanConfig)


class SplitConfig(StrictModel):
    d_pretrain_tokens: int = Field(gt=0)  # ‖D_pretrain‖
    oracle_tokens: int = Field(default=0, ge=0)  # unique tokens available to the oracle (0 = no oracle)
    heldout_tokens: int = Field(default=0, ge=0)  # held-out perplexity set taken from the rest of the pool
    max_doc_tokens: int = Field(default=MAX_DOC_TOKENS, gt=0)  # §3.4.1


# --------------------------------------------------------------------------- smoke corpus
_TOPIC_WORDS = [
    "river bridge water boat fishing harbor tide stream bank flood",
    "violin orchestra concert melody symphony chord piano stage composer tune",
    "volcano lava eruption magma crater ash island rock smoke heat",
    "football goal stadium league striker referee team match coach fans",
    "bread flour oven yeast dough bakery butter crust loaf baker",
    "galaxy telescope star orbit planet comet moon space light dust",
    "election vote parliament campaign ballot senator party law debate citizen",
    "garden tomato soil seed harvest compost flower rain root leaf",
    "computer processor memory software compiler kernel code data screen chip",
    "mountain trail summit climber glacier ridge snow rope peak valley",
    "hospital doctor patient surgery nurse clinic medicine fever heart care",
    "train railway station locomotive ticket platform track carriage driver route",
    "painting canvas brush museum portrait gallery color artist frame sketch",
    "coffee bean roast espresso barista grinder milk cup aroma cafe",
    "forest wolf deer pine owl hunter moss trees fox path",
    "bank loan interest mortgage savings credit money debt account rate",
    "chess bishop knight opening endgame grandmaster pawn board move queen",
    "desert camel dune oasis sand caravan sun dry wind nomad",
    "theater actor stage script rehearsal curtain play audience scene role",
    "ocean whale coral reef diver current wave fish shell deep",
]
_COMMON = [
    "the",
    "a",
    "of",
    "and",
    "to",
    "in",
    "is",
    "was",
    "for",
    "on",
    "that",
    "with",
    "as",
    "by",
    "it",
    "from",
    "at",
    "this",
    "are",
    "be",
    "have",
    "had",
    "one",
    "many",
    "some",
    "new",
    "old",
    "people",
    "time",
    "year",
    "day",
    "way",
    "said",
    "made",
    "after",
    "before",
    "very",
    "more",
    "most",
    "often",
    "also",
    "when",
    "where",
    "while",
    "because",
    "about",
    "over",
    "under",
    "near",
    "every",
    "each",
    "local",
    "small",
    "large",
]
TOPIC_WORD_FRACTION = 0.6  # same-topic documents share vocabulary but almost never 13-token shingles


def synthetic_corpus(n_docs: int, n_topics: int, seed: int) -> Iterator[str]:
    """Topical documents for ``smoke``: words drawn from a topic list mixed with common words.

    Same-topic documents are close in embedding space (hashing embedder: median cosine ≈ 0.72 against
    ≈ 0.22 across topics), so nearest neighbours are meaningful, while random word order keeps them from
    sharing 13-token shingles, so the near-duplicate rule removes only true copies.
    """
    rng = random.Random(derive_seed(seed, "sbp-synthetic-corpus"))
    topics = [_TOPIC_WORDS[i % len(_TOPIC_WORDS)].split() for i in range(n_topics)]
    for i in range(n_docs):
        words = topics[rng.randrange(n_topics)]
        sents = []
        for _ in range(rng.randint(4, 8)):
            k = rng.randint(8, 14)
            ws = [
                rng.choice(words) if rng.random() < TOPIC_WORD_FRACTION else rng.choice(_COMMON)
                for _ in range(k)
            ]
            sents.append(" ".join(ws).capitalize() + ".")
        if i % 97 == 0:  # a few messy documents so that cleaning has something to do
            sents.append("\n\n\n\nSee https://example.org/" + "x" * 150 + " for details.")
        yield " ".join(sents)


def _iter_raw(cfg: CorpusConfig, seed: int) -> Iterator[str]:
    if cfg.source == "synthetic":
        yield from synthetic_corpus(cfg.synthetic_docs, cfg.synthetic_topics, seed)
        return
    if cfg.source == "local":
        if not cfg.path:
            raise ValueError("corpus.source=local needs corpus.path")
        p = Path(cfg.path)
        files = sorted([*p.glob("*.txt"), *p.glob("*.jsonl")]) if p.is_dir() else [p]
        for f in files:
            if f.suffix == ".jsonl":
                with f.open(encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            yield json.loads(line)["text"]
            else:
                yield f.read_text(encoding="utf-8")
        return
    from datasets import load_dataset  # network; never used by tests or smoke

    for row in load_dataset(cfg.hf_id, split="train", streaming=True):
        yield row["text"]


def build_pool(cfg: CorpusConfig, out_dir: str | Path, *, seed: int = 0) -> dict[str, int]:
    """Clean raw documents into a sharded JSONL pool ``{"id", "text"}``."""
    stats = {"seen": 0, "empty": 0, "kept": 0, "chars": 0}
    with ShardedJsonlWriter(out_dir, metadata={"source": cfg.source}) as w:
        for raw in _iter_raw(cfg, seed):
            if cfg.max_pool_docs is not None and stats["seen"] >= cfg.max_pool_docs:
                break
            stats["seen"] += 1
            text = clean_text(raw, cfg.clean)
            if len(text) < max(1, cfg.clean.min_doc_chars):
                stats["empty"] += 1
                continue
            w.write({"id": stats["kept"], "text": text})
            stats["kept"] += 1
            stats["chars"] += len(text)
    return stats


# --------------------------------------------------------------------------- split
@dataclass(frozen=True)
class Selection:
    d_pretrain: np.ndarray  # pool indices, sorted
    oracle: np.ndarray
    heldout: np.ndarray
    tokens: dict[str, int]
    too_long: int


def select_documents(lengths: Sequence[int], cfg: SplitConfig, *, seed: int) -> Selection:
    """Uniform sampling without replacement through seeded keys (pure function of lengths and seed)."""
    n = len(lengths)
    lens = np.asarray(lengths, dtype=np.int64)
    keys = np.random.default_rng(derive_seed(seed, "sbp-pool-keys")).random(n)
    order = np.argsort(keys, kind="stable")
    eligible = lens <= cfg.max_doc_tokens
    too_long = int((~eligible).sum())
    d_pre: list[int] = []
    oracle: list[int] = []
    held: list[int] = []
    t_pre = t_orc = t_held = 0
    oracle_target = max(cfg.oracle_tokens, cfg.d_pretrain_tokens) if cfg.oracle_tokens else 0
    for i in order:
        if not eligible[i]:
            continue
        n_i = int(lens[i])
        if t_pre < cfg.d_pretrain_tokens:
            d_pre.append(int(i))
            t_pre += n_i
            if oracle_target:
                oracle.append(int(i))
                t_orc += n_i
        elif oracle_target and t_orc < oracle_target:
            oracle.append(int(i))
            t_orc += n_i
        elif t_held < cfg.heldout_tokens:
            held.append(int(i))
            t_held += n_i
        else:
            break
    if t_pre < cfg.d_pretrain_tokens:
        raise ValueError(
            f"the pool has only {t_pre} eligible tokens; D_pretrain needs {cfg.d_pretrain_tokens}"
        )
    if oracle_target and t_orc < oracle_target:
        raise ValueError(f"the pool has only {t_orc} eligible tokens; the oracle needs {oracle_target}")
    return Selection(
        d_pretrain=np.sort(np.asarray(d_pre, dtype=np.int64)),
        oracle=np.sort(np.asarray(oracle, dtype=np.int64)),
        heldout=np.sort(np.asarray(held, dtype=np.int64)),
        tokens={"d_pretrain": t_pre, "oracle": t_orc, "heldout": t_held},
        too_long=too_long,
    )


def count_pool_tokens(pool_dir: str | Path, tokenizer: Any, *, batch: int = 256) -> list[int]:
    lengths: list[int] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            enc = tokenizer(buf, add_special_tokens=False)["input_ids"]
            lengths.extend(len(e) for e in enc)
            buf.clear()

    for rec in read_sharded_jsonl(pool_dir):
        buf.append(rec["text"])
        if len(buf) >= batch:
            flush()
    flush()
    return lengths


def write_subsets(pool_dir: str | Path, subsets: dict[str, tuple[np.ndarray, Path]]) -> dict[str, int]:
    """Stream the pool once and write each subset with dense ids (pool order is kept)."""
    members = {name: set(idx.tolist()) for name, (idx, _) in subsets.items()}
    writers = {name: ShardedJsonlWriter(path) for name, (_, path) in subsets.items()}
    counts = dict.fromkeys(subsets, 0)
    try:
        for i, rec in enumerate(read_sharded_jsonl(pool_dir)):
            for name, m in members.items():
                if i in m:
                    writers[name].write({"id": counts[name], "text": rec["text"], "pool_id": i})
                    counts[name] += 1
    finally:
        for w in writers.values():
            w.close()
    return counts


def split_pool(
    pool_dir: str | Path,
    tokenizer: Any,
    cfg: SplitConfig,
    out: dict[str, Path],
    *,
    seed: int = 0,
    count_tokens: Callable[[str | Path, Any], list[int]] = count_pool_tokens,
) -> dict[str, Any]:
    """Write ``out["d_pretrain"]`` (and ``out["oracle"]``, ``out["heldout"]`` when requested)."""
    lengths = count_tokens(pool_dir, tokenizer)
    sel = select_documents(lengths, cfg, seed=seed)
    subsets = {"d_pretrain": (sel.d_pretrain, out["d_pretrain"])}
    if len(sel.oracle):
        subsets["oracle"] = (sel.oracle, out["oracle"])
    if len(sel.heldout):
        subsets["heldout"] = (sel.heldout, out["heldout"])
    docs = write_subsets(pool_dir, subsets)
    return {"pool_docs": len(lengths), "too_long": sel.too_long, "docs": docs, "tokens": sel.tokens}


def iter_texts(directory: str | Path) -> Iterator[str]:
    for rec in read_sharded_jsonl(directory):
        yield rec["text"]
