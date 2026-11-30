"""LM-as-judge runner for the SBP analyses (§3.5.2, App. B.2).

The thesis implements Repetition, Pair-irrelevance, Pair-copying (§3.5.2, L2507-2509), Non-factual (App.
B.2.2) and the mideval metrics (App. B.2.3) "using LM-as-judge" and names no judge model ("an external
LM"), so the model is configuration (``LLMConfig.model`` or :attr:`JudgeSettings.model`).

:func:`run_judge` fills a prompt template for every item, sends the requests through
:class:`csia.core.llm.LLMClient` (cache, budget, rate limits and retries live there), parses each answer and
re-samples the items whose answer could not be parsed with a new ``sample_index`` (a distinct cache entry),
up to :attr:`JudgeSettings.max_attempts` samples per item. Items that never parse are reported as
unparsed and left out of the rate's denominator (:class:`Rate` keeps the count).

Rates come with percentile-bootstrap confidence intervals over items (:func:`csia.core.eval.bootstrap_ci`;
the thesis reports point estimates only).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

import numpy as np
from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.eval import bootstrap_ci
from csia.core.llm import CostEstimate, LLMClient, LLMRequest, PriceTable, estimate_tokens
from csia.core.llm.client import DEFAULT_PRICING
from csia.sbp.analysis.prompts import fill_prompt, load_prompt

T = TypeVar("T")
Factuality = Literal["undefined", "factual", "non_factual"]


class JudgeSettings(StrictModel):
    """How judge requests are built. ``None`` means "use the LLM config's default"."""

    model: str | None = None
    temperature: float | None = None
    max_tokens: int = Field(default=256, gt=0)
    # First sample plus re-samples when the answer has no valid verdict.
    max_attempts: int = Field(default=3, ge=1)
    # Truncate every document to this many characters before filling the prompt (None = never).
    max_doc_chars: int | None = Field(default=None, gt=0)
    bootstrap_resamples: int = Field(default=10_000, gt=0)  # default number of bootstrap resamples
    ci_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    seed: int = 0


@dataclass(frozen=True)
class JudgeOutcome(Generic[T]):
    """Parsed verdict for one item (``None`` if no sample could be parsed), with the attempts used."""

    value: T | None
    attempts: int
    raw: str

    @property
    def ok(self) -> bool:
        return self.value is not None


@dataclass(frozen=True)
class Rate:
    """Fraction of judged items with a property, with a bootstrap CI over items."""

    name: str
    rate: float | None
    ci_low: float | None
    ci_high: float | None
    n: int  # items with a parsed verdict (the denominator)
    n_positive: int
    n_unparsed: int
    level: float = 0.95

    def complement(self, name: str) -> Rate:
        """``1 - rate`` (e.g. Non-repetition from Repetition); the CI is reflected."""
        if self.rate is None:
            return Rate(name, None, None, None, self.n, 0, self.n_unparsed, self.level)
        assert self.ci_low is not None and self.ci_high is not None
        return Rate(
            name,
            1.0 - self.rate,
            1.0 - self.ci_high,
            1.0 - self.ci_low,
            self.n,
            self.n - self.n_positive,
            self.n_unparsed,
            self.level,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rate": self.rate,
            "ci": None if self.ci_low is None else [self.ci_low, self.ci_high],
            "ci_level": self.level,
            "n": self.n,
            "n_positive": self.n_positive,
            "n_unparsed": self.n_unparsed,
        }

    def __str__(self) -> str:
        if self.rate is None:
            return f"{self.name}: n/a (0 parsed, {self.n_unparsed} unparsed)"
        return (
            f"{self.name}: {self.rate:.3f} [{self.ci_low:.3f}, {self.ci_high:.3f}] "
            f"(n={self.n}, unparsed={self.n_unparsed})"
        )


# --------------------------------------------------------------------------- parsing
_VERDICT_LINE = re.compile(r"^[\s>*_#`\"']*verdict[\s*_`\"']*[:：]\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_LABEL_JUNK = re.compile(r"[*_`\"'<>\[\]()]")
_SEP = re.compile(r"[\s\-_/]+")


def _norm_label(text: str) -> str:
    return _SEP.sub(" ", _LABEL_JUNK.sub(" ", text)).strip(" .,:;!").upper()


def parse_verdict(text: str, labels: Sequence[str]) -> str | None:
    """Canonical label from the last ``Verdict: <LABEL>`` line of ``text``, or ``None``.

    Case, Markdown emphasis, quotes, brackets, hyphens vs spaces and trailing punctuation are ignored.
    A label followed by more words ("Verdict: RELEVANT, because ...") is accepted; when several labels
    match the start, the longest wins ("NOT REPETITIVE" before "REPETITIVE"). An echo of the answer
    template ("RELEVANT or IRRELEVANT") is rejected.
    """
    lines = _VERDICT_LINE.findall(text)
    if not lines:
        return None
    answer = _norm_label(lines[-1])
    best: str | None = None
    for label in labels:
        key = _norm_label(label)
        if re.match(re.escape(key) + r"(?![A-Z0-9])", answer) and (
            best is None or len(key) > len(_norm_label(best))
        ):
            best = label
    if best is not None and answer[len(_norm_label(best)) :].lstrip(" .,:;!").startswith("OR "):
        return None
    return best


_FACT_TRUE_FALSE = re.compile(
    r"<\s*well[\s_-]*defined\s*>\s*(true|false)\s*<\s*/\s*well[\s_-]*defined\s*>", re.IGNORECASE
)
_FACT_UNDEFINED = re.compile(r"<\s*not[\s_-]*well[\s_-]*defined\s*>", re.IGNORECASE)


def parse_factuality(text: str) -> Factuality | None:
    """Answer of the B.2.2 prompt: ``<not well defined>`` → "undefined" (Table B.5 "Factuality
    undefined"), ``<well defined>True`` → "factual" ("No factual error"), ``<well defined>False`` →
    "non_factual" ("Factual error"). If several answers appear, the last one counts."""
    hits: list[tuple[int, Factuality]] = [
        (m.start(), "factual" if m.group(1).lower() == "true" else "non_factual")
        for m in _FACT_TRUE_FALSE.finditer(text)
    ]
    hits += [(m.start(), "undefined") for m in _FACT_UNDEFINED.finditer(text)]
    if not hits:
        return None
    return max(hits)[1]


# --------------------------------------------------------------------------- running a judge
def _truncate(fields: Mapping[str, str], max_chars: int | None) -> dict[str, str]:
    if max_chars is None:
        return dict(fields)
    return {k: v if len(v) <= max_chars else v[:max_chars] for k, v in fields.items()}


def build_request(
    template: str, fields: Mapping[str, str], settings: JudgeSettings, *, attempt: int, tag: str
) -> LLMRequest:
    return LLMRequest.from_prompt(
        fill_prompt(template, **_truncate(fields, settings.max_doc_chars)),
        model=settings.model,
        max_tokens=settings.max_tokens,
        temperature=settings.temperature,
        sample_index=attempt,
        tag=tag,
    )


async def run_judge(
    client: LLMClient,
    prompt_name: str,
    items: Sequence[Mapping[str, str]],
    parse: Callable[[str], T | None],
    settings: JudgeSettings,
    *,
    tag: str,
) -> list[JudgeOutcome[T]]:
    """Judge every item with ``prompt_name``; unparsable answers are re-sampled (new ``sample_index``)."""
    template = load_prompt(prompt_name)
    values: list[T | None] = [None] * len(items)
    raws = [""] * len(items)
    attempts = [0] * len(items)
    todo = list(range(len(items)))
    for attempt in range(settings.max_attempts):
        if not todo:
            break
        requests = [build_request(template, items[i], settings, attempt=attempt, tag=tag) for i in todo]
        completions = await client.batch(requests)
        for i, comp in zip(todo, completions, strict=True):
            attempts[i] = attempt + 1
            raws[i] = "" if comp is None else comp.text
            values[i] = parse(raws[i])
        todo = [i for i in todo if values[i] is None]
    return [JudgeOutcome(v, a, r) for v, a, r in zip(values, attempts, raws, strict=True)]


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run an analysis coroutine from synchronous code (CLI, pipeline stages)."""
    return asyncio.run(coro)


# --------------------------------------------------------------------------- rates
def rate_of(
    name: str,
    outcomes: Sequence[JudgeOutcome[Any]],
    is_positive: Callable[[Any], bool],
    settings: JudgeSettings,
) -> Rate:
    """Fraction of parsed outcomes for which ``is_positive(value)``; unparsed items are excluded."""
    parsed = [o.value for o in outcomes if o.value is not None]
    n_unparsed = len(outcomes) - len(parsed)
    if not parsed:
        return Rate(name, None, None, None, 0, 0, n_unparsed, settings.ci_level)
    flags = np.array([1.0 if is_positive(v) else 0.0 for v in parsed])
    ci = bootstrap_ci(
        flags, n_resamples=settings.bootstrap_resamples, level=settings.ci_level, seed=settings.seed
    )
    return Rate(name, ci.estimate, ci.low, ci.high, len(parsed), int(flags.sum()), n_unparsed, ci.level)


def label_rate(
    name: str, outcomes: Sequence[JudgeOutcome[str]], positive: str, settings: JudgeSettings
) -> Rate:
    return rate_of(name, outcomes, lambda v: v == positive, settings)


# --------------------------------------------------------------------------- sampling and cost
def sample_indices(n_total: int, k: int | None, seed: int) -> list[int]:
    """Up to ``k`` distinct indices of ``range(n_total)`` drawn uniformly (sorted); all if ``k`` is None
    or ``k >= n_total``."""
    if k is None or k >= n_total:
        return list(range(n_total))
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n_total, size=k, replace=False))


def default_prices() -> PriceTable:
    return PriceTable.from_yaml(DEFAULT_PRICING)


def estimate_judge_cost(
    prompt_name: str,
    items: Sequence[Mapping[str, str]],
    settings: JudgeSettings,
    *,
    model: str,
    prices: PriceTable | None = None,
    expected_output_tokens: int | None = None,
) -> CostEstimate:
    """One request per item (re-samples not included). Output tokens default to ``max_tokens``, an upper
    bound; the designed prompts ask for two short lines (~30-60 tokens)."""
    prices = prices if prices is not None else default_prices()
    template = load_prompt(prompt_name)
    out = expected_output_tokens if expected_output_tokens is not None else settings.max_tokens
    model_name = settings.model or model
    total = CostEstimate(usd=0.0)
    for fields in items:
        text = fill_prompt(template, **_truncate(fields, settings.max_doc_chars))
        total = total + CostEstimate.for_requests(model_name, 1, estimate_tokens(text), out, prices)
    return total
