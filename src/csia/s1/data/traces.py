"""Reasoning traces from a teacher "thinking" model (App. B.4.1).

The thesis used ``gemini-2.0-flash-thinking-exp-1219`` (Gemini Thinking Experimental), whose API returned
the reasoning trace separately (DECISIONS D-S1-1). Current hosted models (Claude, GPT, Gemini) return
summarised or no reasoning, so the raw trace is only available from an open-weights reasoning model served
locally (e.g. an R1-style model behind vLLM's OpenAI-compatible server) that writes its reasoning between
delimiters — or from the released datasets (``--use-released``, DECISIONS D-S1-14). The trace and the
final attempt are split with configurable delimiters (default ``<think>…</think>``).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import ProgressLedger
from csia.core.llm import BudgetExceeded, LLMClient, LLMRequest
from csia.s1.data.schema import S1Example

log = logging.getLogger(__name__)


class TraceConfig(StrictModel):
    think_open: str = "<think>"
    think_close: str = "</think>"
    max_tokens: int = Field(default=32_768, gt=0)
    retries: int = Field(default=2, ge=0)


def split_trace(text: str, cfg: TraceConfig) -> tuple[str, str] | None:
    """(thinking, attempt) or None if the delimiters are missing / either part is empty."""
    start = text.find(cfg.think_open)
    end = text.find(cfg.think_close, start + len(cfg.think_open) if start != -1 else 0)
    if end == -1:
        return None
    thinking = text[start + len(cfg.think_open) : end] if start != -1 else text[:end]
    attempt = text[end + len(cfg.think_close) :]
    thinking, attempt = thinking.strip(), attempt.strip()
    return (thinking, attempt) if thinking and attempt else None


async def generate_traces(
    teacher: LLMClient, examples: Sequence[S1Example], cfg: TraceConfig, ledger: ProgressLedger | None = None
) -> int:
    """Fill ``thinking``/``attempt`` (or ``teacher_error``) in place. Returns the number of errors."""

    async def one(ex: S1Example) -> None:
        if ledger is not None and ledger.is_done("traces", ex.id):
            p = ledger.payload("traces", ex.id)
            ex.thinking, ex.attempt, ex.teacher_error = p["thinking"], p["attempt"], p["error"]
            return
        err: str | None = "unparseable trace"
        for i in range(cfg.retries + 1):
            try:
                out = await teacher.complete(
                    LLMRequest.from_prompt(
                        ex.question, max_tokens=cfg.max_tokens, sample_index=i, tag="s1/traces"
                    )
                )
            except BudgetExceeded:
                raise
            except Exception as exc:  # API error: recorded, filtered later (App. B.4.2 "API errors")
                err = f"{type(exc).__name__}: {exc}"[:300]
                continue
            parts = split_trace(out.text, cfg)
            if parts is not None:
                ex.thinking, ex.attempt = parts
                err = None
                break
        ex.teacher_error = err
        if ledger is not None:
            ledger.mark(
                "traces", ex.id, payload={"thinking": ex.thinking, "attempt": ex.attempt, "error": err}
            )

    await asyncio.gather(*(one(e) for e in examples))
    return sum(e.teacher_error is not None for e in examples)
