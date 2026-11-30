"""EntiGraph synthetic data augmentation (§2.2.2, Ap. A.1, A.6.1).

For each document D:

1. *Entity extraction*: one prompted call returns ``{"summary", "entities"}`` (robust parsing,
   re-sampled up to ``entity_attempts`` times).
2. *Relation analysis*: for **all pairs** of entities and a **subset of triplets** (uniform sampling
   without replacement — the official code shuffles all triplets and processes them in order — until a
   per-document token budget is reached), the relation prompts are applied with the full document in
   context.
3. ``D_EntiGraph`` = all step-2 outputs (§2.2.2: "we collect all sampled synthetic texts from Step 2";
   the summary is excluded by default, DECISIONS D-EG-2).

Generation is asynchronous and resumable: every finished unit (entities of a document, one
pair/triplet) is stored in a :class:`~csia.core.data.ProgressLedger`, and LLM calls go through the
on-disk cache. Per-document statistics (raw tokens, #entities, synthetic tokens) reproduce Fig. A.1.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import random
from dataclasses import asdict, dataclass, field
from math import comb
from pathlib import Path
from typing import Any

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import ProgressLedger, ShardedJsonlWriter, write_jsonl
from csia.core.llm import BudgetExceeded, CostEstimate, LLMClient, LLMRequest, estimate_tokens
from csia.core.repro import derive_seed
from csia.entigraph.data.schema import Article, Corpus
from csia.entigraph.synth.parsing import parse_entities
from csia.entigraph.synth.prompts import (
    ENTITY_EXTRACTION_SYSTEM,
    THREE_ENTITY_RELATION_SYSTEM,
    TWO_ENTITY_RELATION_SYSTEM,
    entity_user_message,
    relation_user_message,
)

log = logging.getLogger(__name__)

# §2.4.1 / Ap. A.2: 455M tokens with gpt-4-turbo; 334M with Llama 3.1 8B Instruct (§2.5.1).
PAPER_TOKENS_GPT4_TURBO = 455_000_000
PAPER_TOKENS_LLAMA31_8B = 334_000_000


class EntiGraphSynthConfig(StrictModel):
    include_summary: bool = False  # DECISIONS D-EG-2
    max_entities: int | None = Field(default=None, gt=1)  # cost control; None = all extracted
    pairs: bool = True
    triplets: bool = True
    tokens_per_doc: int | None = Field(default=None, gt=0)  # triplets fill each document up to this
    total_tokens: int | None = Field(default=None, gt=0)  # split evenly over documents if per-doc unset
    max_triplets_per_doc: int | None = Field(default=None, ge=0)
    entity_attempts: int = Field(default=5, ge=1)
    max_tokens_entities: int = Field(default=2048, gt=0)
    max_tokens_relations: int = Field(default=2048, gt=0)
    triplet_batch: int = Field(default=16, gt=0)
    # used by --dry-run only: entities per document assumed before extraction has happened
    estimate_entities_per_doc: int = Field(default=20, gt=1)


@dataclass
class DocStats:
    uid: str
    raw_tokens: int
    n_entities: int = 0
    n_pairs: int = 0
    n_triplets: int = 0
    synthetic_tokens: int = 0
    failed: bool = False


@dataclass
class SynthResult:
    corpus_dir: str
    n_texts: int
    synthetic_tokens: int
    docs: list[DocStats] = field(default_factory=list)
    budget_exhausted: bool = False

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("docs")
        return d


def _unit_key(uid: str, entities: tuple[str, ...]) -> str:
    return uid + "\x1f" + "\x1f".join(entities)


class EntiGraphGenerator:
    def __init__(
        self, client: LLMClient, cfg: EntiGraphSynthConfig, out_dir: str | Path, seed: int = 0
    ) -> None:
        self.client = client
        self.cfg = cfg
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = ProgressLedger(self.out_dir / "ledger.sqlite")
        self.seed = seed

    # ------------------------------------------------------------------ step 1
    async def extract_entities(self, art: Article) -> tuple[str, list[str]] | None:
        done = self.ledger.payload("entities", art.uid)
        if self.ledger.is_done("entities", art.uid):
            return done["summary"], done["entities"]
        for attempt in range(self.cfg.entity_attempts):
            req = LLMRequest.from_prompt(
                entity_user_message(art.content),
                system=ENTITY_EXTRACTION_SYSTEM,
                max_tokens=self.cfg.max_tokens_entities,
                sample_index=attempt,  # a new sample on each retry (a cached broken answer would repeat)
                tag="entigraph/entities",
            )
            out = await self.client.complete(req)
            parsed = parse_entities(out.text)
            if parsed is not None:
                summary, ents = parsed
                if self.cfg.max_entities is not None:
                    ents = ents[: self.cfg.max_entities]
                self.ledger.mark("entities", art.uid, payload={"summary": summary, "entities": ents})
                return summary, ents
        self.ledger.mark("entities", art.uid, status="failed")
        log.warning("entity extraction failed %d times for %s", self.cfg.entity_attempts, art.uid)
        return None

    # ------------------------------------------------------------------ step 2
    async def relation(self, art: Article, ents: tuple[str, ...]) -> str:
        key = _unit_key(art.uid, ents)
        if self.ledger.is_done("relations", key):
            text: str = self.ledger.payload("relations", key)["text"]
            return text
        system = TWO_ENTITY_RELATION_SYSTEM if len(ents) == 2 else THREE_ENTITY_RELATION_SYSTEM
        req = LLMRequest.from_prompt(
            relation_user_message(art.content, ents),
            system=system,
            max_tokens=self.cfg.max_tokens_relations,
            tag=f"entigraph/relations-{len(ents)}",
        )
        out = await self.client.complete(req)
        self.ledger.mark("relations", key, payload={"text": out.text})
        return out.text

    def per_doc_budget(self, n_docs: int) -> int | None:
        if self.cfg.tokens_per_doc is not None:
            return self.cfg.tokens_per_doc
        if self.cfg.total_tokens is not None:
            return max(1, self.cfg.total_tokens // max(1, n_docs))
        return None

    async def process(self, art: Article, budget: int | None) -> tuple[DocStats, list[dict[str, Any]]]:
        stats = DocStats(art.uid, estimate_tokens(art.text))
        extracted = await self.extract_entities(art)
        if extracted is None:
            stats.failed = True
            return stats, []
        summary, entities = extracted
        stats.n_entities = len(entities)
        records: list[dict[str, Any]] = []
        if self.cfg.include_summary and summary:
            records.append({"doc": art.uid, "kind": "summary", "entities": [], "text": summary})
        if self.cfg.pairs:
            pairs = list(itertools.combinations(entities, 2))
            texts = await asyncio.gather(*(self.relation(art, p) for p in pairs))
            for p, t in zip(pairs, texts, strict=True):
                records.append({"doc": art.uid, "kind": "pair", "entities": list(p), "text": t})
            stats.n_pairs = len(pairs)
        stats.synthetic_tokens = sum(estimate_tokens(r["text"]) for r in records)
        if self.cfg.triplets:
            triplets = list(itertools.combinations(entities, 3))
            random.Random(derive_seed(self.seed, "triplets", art.uid)).shuffle(triplets)
            if self.cfg.max_triplets_per_doc is not None:
                triplets = triplets[: self.cfg.max_triplets_per_doc]
            i = 0
            while i < len(triplets) and (budget is None or stats.synthetic_tokens < budget):
                size = self.cfg.triplet_batch
                if budget is not None and records:
                    # do not request (and pay for) more triplets than the remaining budget needs
                    avg = max(1, stats.synthetic_tokens // len(records))
                    size = max(1, min(size, -(-(budget - stats.synthetic_tokens) // avg)))
                batch = triplets[i : i + size]
                texts = await asyncio.gather(*(self.relation(art, trip) for trip in batch))
                for trip, text in zip(batch, texts, strict=True):
                    if budget is not None and stats.synthetic_tokens >= budget:
                        break
                    records.append({"doc": art.uid, "kind": "triplet", "entities": list(trip), "text": text})
                    stats.n_triplets += 1
                    stats.synthetic_tokens += estimate_tokens(text)
                i += len(batch)
        return stats, records

    async def run_async(self, corpus: Corpus) -> SynthResult:
        budget = self.per_doc_budget(len(corpus))
        results: list[tuple[DocStats, list[dict[str, Any]]] | None] = [None] * len(corpus)
        exhausted = False

        async def one(i: int, art: Article) -> None:
            nonlocal exhausted
            try:
                results[i] = await self.process(art, budget)
            except BudgetExceeded as exc:
                exhausted = True
                log.warning("budget exhausted while processing %s: %s", art.uid, exc)

        await asyncio.gather(*(one(i, a) for i, a in enumerate(corpus.articles)))
        return self._write(corpus, results, exhausted)

    def run(self, corpus: Corpus) -> SynthResult:
        return asyncio.run(self.run_async(corpus))

    def _write(
        self, corpus: Corpus, results: list[tuple[DocStats, list[dict[str, Any]]] | None], exhausted: bool
    ) -> SynthResult:
        corpus_dir = self.out_dir / "corpus"
        if corpus_dir.exists():
            for f in corpus_dir.iterdir():
                f.unlink()
        docs: list[DocStats] = []
        n = 0
        with ShardedJsonlWriter(corpus_dir, records_per_shard=50_000, metadata={"method": "entigraph"}) as w:
            for art, res in zip(corpus.articles, results, strict=True):
                if res is None:
                    docs.append(DocStats(art.uid, estimate_tokens(art.text), failed=True))
                    continue
                stats, records = res
                docs.append(stats)
                for r in records:
                    w.write(r)
                    n += 1
        write_jsonl(self.out_dir / "doc_stats.jsonl", (asdict(d) for d in docs))
        total = sum(d.synthetic_tokens for d in docs)
        return SynthResult(str(corpus_dir), n, total, docs, exhausted)


def estimate_entigraph_cost(corpus: Corpus, client: LLMClient, cfg: EntiGraphSynthConfig) -> CostEstimate:
    """Pre-run estimate for ``--dry-run`` (entities per document assumed; outputs at ``max_tokens``)."""
    model = client.config.model
    prompt_overhead = estimate_tokens(ENTITY_EXTRACTION_SYSTEM)
    est = CostEstimate(usd=0.0)
    e = cfg.max_entities or cfg.estimate_entities_per_doc
    n_docs = max(1, len(corpus))
    budget = cfg.tokens_per_doc or (cfg.total_tokens // n_docs if cfg.total_tokens else None)
    for art in corpus:
        doc_in = estimate_tokens(art.content) + prompt_overhead
        n_pairs = comb(e, 2) if cfg.pairs else 0
        n_trip = comb(e, 3) if cfg.triplets else 0
        if cfg.max_triplets_per_doc is not None:
            n_trip = min(n_trip, cfg.max_triplets_per_doc)
        if budget is not None:
            remaining = max(0, budget - n_pairs * cfg.max_tokens_relations)
            n_trip = min(n_trip, -(-remaining // cfg.max_tokens_relations))
        n_req = 1 + n_pairs + n_trip
        est = est + CostEstimate.for_requests(
            model,
            n_req,
            n_req * doc_in,
            cfg.max_tokens_entities + (n_pairs + n_trip) * cfg.max_tokens_relations,
            client.prices,
        )
    return est
