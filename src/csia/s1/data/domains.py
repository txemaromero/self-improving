"""Domain classification with the Mathematics Subject Classification (App. B.4.2).

Each question is classified by an LLM (Claude 3.5 Sonnet in the thesis, DECISIONS D-S1-1) given the MSC
rubric; the response must end with the two-digit code (official ``data/featurization.py``). Unparseable
responses are re-sampled (new ``sample_index``) up to ``attempts`` times.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from csia.core.llm import LLMClient, LLMRequest
from csia.s1.data.schema import S1Example
from csia.s1.prompts import MSC_SYSTEM, msc_titles, msc_user_message, parse_msc_code


async def classify_domain(client: LLMClient, question: str, *, attempts: int = 3) -> str | None:
    for i in range(attempts):
        out = await client.complete(
            LLMRequest.from_prompt(
                msc_user_message(question), system=MSC_SYSTEM, sample_index=i, tag="s1/domain"
            )
        )
        code = parse_msc_code(out.text)
        if code is not None:
            return code
    return None


async def classify_all(client: LLMClient, examples: Sequence[S1Example], *, attempts: int = 3) -> int:
    """Fill ``domain`` in place; returns the number of questions left unclassified."""

    async def one(ex: S1Example) -> None:
        if ex.domain is None:
            ex.domain = await classify_domain(client, ex.question, attempts=attempts)

    await asyncio.gather(*(one(e) for e in examples))
    return sum(e.domain is None for e in examples)


def domain_title(code: str | None) -> str:
    return msc_titles().get(code or "", "unclassified")
