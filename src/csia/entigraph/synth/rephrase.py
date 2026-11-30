"""Synthetic-data baselines that repeatedly prompt over each article (§2.4.1, Ap. A.3, A.6.2).

* **Rephrase CPT**: the easy/medium/hard rephrase prompts at temperature 1.0 (§2.4.1), until 38M tokens on
  QuALITY (22M on Coursera, §2.5.3).
* **QA SFT**: the question-answer prompt at temperature 1.0, until 28M tokens (Ap. A.3).

Both share :class:`RepeatedSynthesizer`: rounds over (article × prompt), each round a new
``sample_index``, until the token budget is reached. Resumable through the ledger and the LLM cache.
Temperature: the thesis uses 1.0; with the Anthropic backend that is the API default (DECISIONS D-LLM-1).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import ProgressLedger, ShardedJsonlWriter
from csia.core.llm import BudgetExceeded, CostEstimate, LLMClient, LLMRequest, estimate_tokens
from csia.entigraph.data.schema import Corpus
from csia.entigraph.synth.prompts import QA_SFT_SYSTEM, REPHRASE_SYSTEMS

log = logging.getLogger(__name__)

REPHRASE_TOKENS_QUALITY = 38_000_000  # §2.4.1
REPHRASE_TOKENS_COURSERA = 22_000_000  # §2.5.3
QA_SFT_TOKENS_QUALITY = 28_000_000  # Ap. A.3


class RepeatedSynthConfig(StrictModel):
    total_tokens: int = Field(default=REPHRASE_TOKENS_QUALITY, gt=0)
    max_rounds: int = Field(default=10_000, gt=0)
    max_tokens: int = Field(default=2048, gt=0)
    temperature: float = 1.0  # §2.4.1 / Ap. A.3
    styles: list[str] = Field(default_factory=lambda: ["easy", "medium", "hard"])


@dataclass
class RepeatedResult:
    corpus_dir: str
    n_texts: int
    synthetic_tokens: int
    rounds: int
    budget_exhausted: bool = False

    def to_json(self) -> dict[str, Any]:
        return dict(vars(self))


class RepeatedSynthesizer:
    def __init__(
        self,
        client: LLMClient,
        systems: dict[str, str],
        cfg: RepeatedSynthConfig,
        out_dir: str | Path,
        method: str,
    ) -> None:
        self.client = client
        self.systems = systems
        self.cfg = cfg
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = ProgressLedger(self.out_dir / "ledger.sqlite")
        self.method = method

    async def _one(self, uid: str, content: str, style: str, rnd: int) -> str:
        key = f"{uid}\x1f{style}\x1f{rnd}"
        if self.ledger.is_done(self.method, key):
            text: str = self.ledger.payload(self.method, key)["text"]
            return text
        req = LLMRequest.from_prompt(
            content,
            system=self.systems[style],
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            sample_index=rnd,
            tag=f"{self.method}/{style}",
        )
        out = await self.client.complete(req)
        self.ledger.mark(self.method, key, payload={"text": out.text})
        return out.text

    async def run_async(self, corpus: Corpus) -> RepeatedResult:
        records: list[dict[str, Any]] = []
        total = 0
        rnd = 0
        exhausted = False
        units = [(a, s) for a in corpus.articles for s in self.systems]
        while total < self.cfg.total_tokens and rnd < self.cfg.max_rounds:
            try:
                texts = await asyncio.gather(*(self._one(a.uid, a.content, s, rnd) for a, s in units))
            except BudgetExceeded as exc:
                log.warning("budget exhausted in round %d: %s", rnd, exc)
                exhausted = True
                break
            for (a, s), t in zip(units, texts, strict=True):
                if total >= self.cfg.total_tokens:
                    break
                records.append({"doc": a.uid, "kind": s, "round": rnd, "text": t})
                total += estimate_tokens(t)
            rnd += 1
        corpus_dir = self.out_dir / "corpus"
        if corpus_dir.exists():
            for f in corpus_dir.iterdir():
                f.unlink()
        with ShardedJsonlWriter(corpus_dir, records_per_shard=50_000, metadata={"method": self.method}) as w:
            w.write_many(records)
        return RepeatedResult(str(corpus_dir), len(records), total, rnd, exhausted)

    def run(self, corpus: Corpus) -> RepeatedResult:
        return asyncio.run(self.run_async(corpus))

    def estimate(self, corpus: Corpus) -> CostEstimate:
        """Requests needed to reach the budget if every output used ``max_tokens``-ish tokens."""
        per_round_out = len(corpus) * len(self.systems) * self.cfg.max_tokens
        rounds = min(self.cfg.max_rounds, -(-self.cfg.total_tokens // max(1, per_round_out)))
        n_req = rounds * len(corpus) * len(self.systems)
        inp = rounds * sum(estimate_tokens(a.content) + 120 for a in corpus) * len(self.systems)
        return CostEstimate.for_requests(
            self.client.config.model, n_req, inp, n_req * self.cfg.max_tokens, self.client.prices
        )


def rephrase_synthesizer(
    client: LLMClient, cfg: RepeatedSynthConfig, out_dir: str | Path
) -> RepeatedSynthesizer:
    unknown = set(cfg.styles) - set(REPHRASE_SYSTEMS)
    if unknown:
        raise ValueError(f"unknown rephrase styles {sorted(unknown)}; valid: {sorted(REPHRASE_SYSTEMS)}")
    return RepeatedSynthesizer(client, {s: REPHRASE_SYSTEMS[s] for s in cfg.styles}, cfg, out_dir, "rephrase")


def qa_sft_synthesizer(
    client: LLMClient, cfg: RepeatedSynthConfig, out_dir: str | Path
) -> RepeatedSynthesizer:
    return RepeatedSynthesizer(client, {"qa": QA_SFT_SYSTEM}, cfg, out_dir, "qa_sft")
