"""Closed-book summarization evaluation (§2.4.3, Ap. A.7.2).

Protocol (Ap. A.7.2): an instruction-tuned model summarizes each QuALITY article from its title and author
alone, with the short and long prompts of Table A.1 (DECISIONS D-EG-6). A judge LLM (GPT-4, "gpt-4-turbo as
of Aug. 19, 2024" in the thesis; configurable here) then (i) breaks the summary into atomic claims (Min et
al., 2023); (ii) given the list of claims and the source article, decides whether each claim is true or
false; (iii) for each true claim, decides whether it is *salient* ("contributes to the main message") or
*cosmetic* ("factual details that do not aid understanding"). "For each summary, we obtain the number of
false and salient claims and normalize by the corresponding count from the human summary. We report the
average of these normalized metrics across the QuALITY corpus articles" (Ap. A.7.2). The human summary
(sQuALITY, :mod:`csia.entigraph.data.squality`) goes through the same three stages.

Normalisation, as implemented (``aggregation="mean_of_ratios"``, the default): for article ``i`` and
prompt length ``L``::

    false_ratio[i, L]   = n_false(model summary)   / n_false(human summary)
    salient_ratio[i, L] = n_salient(model summary) / n_salient(human summary)

and the reported numbers are the means of these ratios over articles (Fig. 2.3 axes: "# false claims
relative to human", "# salient claims relative to human"; Human is (1, 1) by construction). The thesis does
not say what happens when the human count is 0, which is common for false claims, nor whether judge failures
are dropped. Choices (configurable, ``zero_human_count``):

* ``"skip"`` (default): an article with a zero human count is left out of that metric's average (the ratio
  is undefined); the number of articles used is reported per metric;
* ``"floor_one"``: divide by ``max(n_human, 1)``;
* ``"add_one"``: ``(n_model + 1) / (n_human + 1)`` for every article.

``aggregation="ratio_of_means"`` reports ``sum_i n_model / sum_i n_human`` instead; both aggregations are
always computed and saved. An article whose claims could not be parsed (model or human summary, after
``parse_retries`` re-samples) is excluded from both and counted in ``n_judge_failures``.

Judge prompt design (the thesis does not print the judge prompts, and the official
repository github.com/ZitongYang/Synthetic_Continued_Pretraining publishes none, checked through the GitHub
API). Versioned files, never edited in place:

* ``prompts/summary_claims_v1.txt``: FActScore-style atomic claims (Min et al., 2023): one piece of
  information per claim, decontextualised (pronouns resolved), no added or dropped information, duplicates
  merged, meta text skipped but thematic/genre statements kept (they can be hallucinated too). The work's
  title and author are given so that claims can name it. Output: a JSON array of strings.
* ``prompts/summary_truth_v1.txt``: stage (ii); the full article plus the numbered claims in one request
  ("we provide both the list of claims and the source article", Ap. A.7.2). True means stated or clearly
  implied; partly correct and unsupported claims are false; outside knowledge is forbidden (the judge may
  know the story). Output: JSON objects ``{"id", "reason", "verdict"}``; the one-sentence reason is a short
  rationale before the label.
* ``prompts/summary_salience_v1.txt``: stage (iii), a separate request with the article and the true claims
  only ("if the claim is true, we further ask..."), with the thesis' definitions of salient and cosmetic
  expanded into examples of each. Output: JSON objects ``{"id", "reason", "label"}``.

Data sections are delimited with ``<article>``, ``<summary>`` and ``<claims>`` tags. Placeholders are
``{title}``, ``{author}``, ``{article}``, ``{summary}`` and ``{claims}``, substituted in a single pass so
that braces in the JSON examples or in the data are left untouched.

Generation defaults not in the thesis come from the official ``interactive.py`` (temperature 0.1,
``max_tokens=2000``, the tokenizer's chat template); the system prompt is off by default (configurable).
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import write_jsonl
from csia.core.eval import bootstrap_ci
from csia.core.infer import Generator, SamplingParams
from csia.core.llm import Completion, CostEstimate, LLMClient, LLMRequest, PriceTable, estimate_tokens
from csia.core.repro import derive_seed
from csia.entigraph.data.schema import Article, format_name
from csia.entigraph.prompts import load_prompt
from csia.entigraph.synth.prompts import summary_prompt

log = logging.getLogger(__name__)

SummaryLength = Literal["short", "long"]
ZeroPolicy = Literal["skip", "floor_one", "add_one"]
Aggregation = Literal["mean_of_ratios", "ratio_of_means"]
HUMAN = "human"

#: Fallback chat format when the tokenizer has no chat template (the smoke tokenizer's special tokens).
FALLBACK_CHAT = "<|user|>\n{prompt}\n<|assistant|>\n"


def _default_lengths() -> list[SummaryLength]:
    return ["short", "long"]  # Ap. A.7.2, Table A.1


class SummarizationConfig(StrictModel):
    lengths: list[SummaryLength] = Field(default_factory=_default_lengths, min_length=1)  # Table A.1
    short_variant: Literal["template", "example"] = "template"  # DECISIONS D-EG-6
    system_prompt: str | None = None
    # Summary sampling: not in the thesis; official interactive.py uses temperature 0.1, max_tokens 2000.
    temperature: float = Field(default=0.1, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    max_new_tokens: int = Field(default=2000, gt=0)
    stop: list[str] = Field(default_factory=list)
    batch_size: int = Field(default=4, gt=0)
    seed: int = 0
    max_articles: int | None = Field(default=None, gt=0)
    # Judge (Ap. A.7.2: GPT-4; the model is the judge client's unless overridden).
    claims_prompt: str = "summary_claims_v1.txt"
    truth_prompt: str = "summary_truth_v1.txt"
    salience_prompt: str = "summary_salience_v1.txt"
    judge_model: str | None = None
    judge_temperature: float | None = None  # None = client default (Anthropic ignores it, D-LLM-1)
    claims_max_tokens: int = Field(default=4096, gt=0)
    verdict_max_tokens: int = Field(default=4096, gt=0)
    parse_retries: int = Field(default=2, ge=0)
    # Normalisation by the human summary (Ap. A.7.2; see the module docstring).
    aggregation: Aggregation = "mean_of_ratios"
    zero_human_count: ZeroPolicy = "skip"
    bootstrap_resamples: int = Field(default=10_000, gt=0)


# --------------------------------------------------------------------------- summary generation
def chat_prompt(tokenizer: Any, prompt: str, system: str | None = None) -> str:
    """Format one user turn with the tokenizer's chat template (generation prompt appended), or with
    :data:`FALLBACK_CHAT` when it has none."""
    if getattr(tokenizer, "chat_template", None):
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return str(text)
    head = f"<|system|>\n{system}\n" if system else ""
    return head + FALLBACK_CHAT.format(prompt=prompt)


def summarization_request(article: Article, length: SummaryLength, cfg: SummarizationConfig) -> str:
    """Table A.1 prompt for this article (title in curly quotes, author as "First Last"; D-EG-6)."""
    return summary_prompt(article.title, format_name(article.author), length, cfg.short_variant)


def generate_summaries(
    generator: Generator, tokenizer: Any, articles: Sequence[Article], cfg: SummarizationConfig
) -> list[dict[str, Any]]:
    """One summary per (article, length): records ``{uid, title, length, prompt, summary, finish_reason}``."""
    jobs = [(a, length) for a in articles for length in cfg.lengths]
    records: list[dict[str, Any]] = []
    for start in range(0, len(jobs), cfg.batch_size):
        batch = jobs[start : start + cfg.batch_size]
        requests = [summarization_request(a, length, cfg) for a, length in batch]
        prompts = [chat_prompt(tokenizer, r, cfg.system_prompt) for r in requests]
        params = SamplingParams(
            n=1,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_new_tokens=cfg.max_new_tokens,
            stop=tuple(cfg.stop),
            seed=derive_seed(cfg.seed, "summaries", start),
        )
        outs = generator.generate(prompts, params)
        for (a, length), req, samples in zip(batch, requests, outs, strict=True):
            s = samples[0]
            records.append(
                {
                    "uid": a.uid,
                    "title": a.title,
                    "length": length,
                    "prompt": req,
                    "summary": s.text.strip(),
                    "finish_reason": s.finish_reason,
                }
            )
    return records


# --------------------------------------------------------------------------- judge prompts and parsing
_PLACEHOLDER = re.compile(r"\{(title|author|article|summary|claims)\}")


def fill_prompt(template: str, **fields: str) -> str:
    """Single-pass ``{name}`` substitution (braces elsewhere, e.g. in JSON examples, are kept)."""
    return _PLACEHOLDER.sub(lambda m: fields[m.group(1)] if m.group(1) in fields else m.group(0), template)


def numbered(claims: Sequence[str]) -> str:
    return "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1))


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json_array(text: str) -> list[Any] | None:
    """First JSON array in ``text`` (code fences and surrounding prose tolerated)."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        start, end = cand.find("["), cand.rfind("]")
        if start == -1 or end <= start:
            continue
        try:
            value = json.loads(cand[start : end + 1])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return value
    return None


def parse_claims(text: str) -> list[str] | None:
    arr = parse_json_array(text)
    if arr is None or not all(isinstance(c, str) for c in arr):
        return None
    return [c.strip() for c in arr if c.strip()]


def parse_labels(text: str, n: int, key: str, positive: str, negative: str) -> list[bool | None] | None:
    """Labels by claim id (1-based). ``None`` entries are claims the judge did not label validly; the whole
    result is ``None`` when no JSON array is found."""
    arr = parse_json_array(text)
    if arr is None:
        return None
    out: list[bool | None] = [None] * n
    for pos, item in enumerate(arr):
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id", pos + 1)
        try:
            i = int(raw_id) - 1
        except (TypeError, ValueError):
            continue
        label = str(item.get(key, "")).strip().lower()
        if 0 <= i < n and label in (positive, negative):
            out[i] = label == positive
    return out


# --------------------------------------------------------------------------- judging
@dataclass
class ClaimCounts:
    n_claims: int = 0
    n_true: int = 0
    n_false: int = 0
    n_salient: int = 0
    n_cosmetic: int = 0
    n_unjudged: int = 0  # claims without a valid verdict, or true claims without a valid salience label


@dataclass
class Judgement:
    uid: str
    source: str  # "human", "short" or "long"
    summary: str
    claims: list[str] = field(default_factory=list)
    verdicts: list[bool | None] = field(default_factory=list)  # True = true claim
    salience: list[bool | None] = field(default_factory=list)  # True = salient; None if not a true claim
    claims_parsed: bool = True

    def counts(self) -> ClaimCounts:
        n_true = sum(v is True for v in self.verdicts)
        n_false = sum(v is False for v in self.verdicts)
        sal = [s for v, s in zip(self.verdicts, self.salience, strict=True) if v is True]
        return ClaimCounts(
            n_claims=len(self.claims),
            n_true=n_true,
            n_false=n_false,
            n_salient=sum(s is True for s in sal),
            n_cosmetic=sum(s is False for s in sal),
            n_unjudged=sum(v is None for v in self.verdicts) + sum(s is None for s in sal),
        )

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "counts": asdict(self.counts())}


@dataclass(frozen=True)
class JudgeItem:
    article: Article
    source: str
    summary: str


def _request(prompt: str, cfg: SummarizationConfig, max_tokens: int, attempt: int, tag: str) -> LLMRequest:
    return LLMRequest.from_prompt(
        prompt,
        model=cfg.judge_model,
        max_tokens=max_tokens,
        temperature=cfg.judge_temperature,
        sample_index=attempt,
        tag=tag,
    )


def _text(c: Completion | None) -> str:
    return "" if c is None else c.text


def judge_summaries(
    judge: LLMClient, items: Sequence[JudgeItem], cfg: SummarizationConfig
) -> list[Judgement]:
    """Run the three judge stages over every item, batching each stage across items (Ap. A.7.2)."""
    claims_t, truth_t, sal_t = (
        load_prompt(p) for p in (cfg.claims_prompt, cfg.truth_prompt, cfg.salience_prompt)
    )
    out = [Judgement(it.article.uid, it.source, it.summary) for it in items]

    def fields(it: JudgeItem) -> dict[str, str]:
        return {
            "title": it.article.title,
            "author": format_name(it.article.author),
            "article": it.article.text,
        }

    # (i) atomic claims
    todo = [i for i, it in enumerate(items) if it.summary.strip()]
    parsed: dict[int, list[str]] = {}
    for attempt in range(cfg.parse_retries + 1):
        if not todo:
            break
        reqs = [
            _request(
                fill_prompt(claims_t, **fields(items[i]), summary=items[i].summary),
                cfg,
                cfg.claims_max_tokens,
                attempt,
                "entigraph/summary-claims",
            )
            for i in todo
        ]
        for i, comp in zip(todo, judge.batch_sync(reqs), strict=True):
            claims = parse_claims(_text(comp))
            if claims is not None:
                parsed[i] = claims
        todo = [i for i in todo if i not in parsed]
    for i in todo:
        out[i].claims_parsed = False
        log.warning("judge: could not parse claims for %s (%s)", items[i].article.uid, items[i].source)
    for i, claims in parsed.items():
        out[i].claims = claims
        out[i].verdicts = [None] * len(claims)
        out[i].salience = [None] * len(claims)

    def label_stage(
        select: list[int],
        claim_lists: dict[int, list[str]],
        template: str,
        key: str,
        pos: str,
        neg: str,
        tag: str,
    ) -> dict[int, list[bool | None]]:
        best: dict[int, list[bool | None]] = {}
        pending = list(select)
        for attempt in range(cfg.parse_retries + 1):
            if not pending:
                break
            reqs = [
                _request(
                    fill_prompt(template, **fields(items[i]), claims=numbered(claim_lists[i])),
                    cfg,
                    cfg.verdict_max_tokens,
                    attempt,
                    tag,
                )
                for i in pending
            ]
            for i, comp in zip(pending, judge.batch_sync(reqs), strict=True):
                labels = parse_labels(_text(comp), len(claim_lists[i]), key, pos, neg)
                if labels is None:
                    continue
                prev = best.get(i)
                if prev is None or sum(x is None for x in labels) < sum(x is None for x in prev):
                    best[i] = labels
            pending = [i for i in pending if i not in best or any(x is None for x in best[i])]
        return best

    # (ii) true / false against the source article
    with_claims = [i for i in parsed if parsed[i]]
    verdicts = label_stage(
        with_claims, parsed, truth_t, "verdict", "true", "false", "entigraph/summary-truth"
    )
    for i, v in verdicts.items():
        out[i].verdicts = v
    # (iii) salient / cosmetic, true claims only
    true_idx = {i: [j for j, v in enumerate(out[i].verdicts) if v is True] for i in with_claims}
    true_claims = {i: [out[i].claims[j] for j in js] for i, js in true_idx.items() if js}
    salience = label_stage(
        list(true_claims), true_claims, sal_t, "label", "salient", "cosmetic", "entigraph/summary-salience"
    )
    for i, labels in salience.items():
        for j, lab in zip(true_idx[i], labels, strict=True):
            out[i].salience[j] = lab
    return out


# --------------------------------------------------------------------------- normalisation (Ap. A.7.2)
def normalised_ratio(model: int, human: int, policy: ZeroPolicy = "skip") -> float | None:
    """Model count relative to the human summary's count (None = undefined, left out of the average)."""
    if policy == "add_one":
        return (model + 1) / (human + 1)
    if human > 0:
        return model / human
    if policy == "skip":
        return None
    if policy == "floor_one":
        return float(model)
    raise ValueError(f"unknown zero-count policy {policy!r}")


@dataclass
class ArticleScore:
    uid: str
    title: str
    length: str
    model: ClaimCounts
    human: ClaimCounts
    false_ratio: float | None
    salient_ratio: float | None
    judge_failure: bool = False


@dataclass
class MetricSummary:
    value: float  # headline, per ``aggregation``
    mean_of_ratios: float
    ci: tuple[float, float] | None  # bootstrap 95% CI of the mean of ratios
    n_articles: int  # articles in the mean of ratios
    ratio_of_means: float
    model_total: int
    human_total: int


@dataclass
class LengthResult:
    length: str
    false_claims: MetricSummary
    salient_claims: MetricSummary
    n_articles: int
    n_judge_failures: int
    mean_claims: float
    mean_human_claims: float


def _metric(
    scores: Sequence[ArticleScore], attr: Literal["false", "salient"], cfg: SummarizationConfig
) -> MetricSummary:
    ok = [s for s in scores if not s.judge_failure]
    ratios = [r for r in (getattr(s, f"{attr}_ratio") for s in ok) if r is not None]
    model_total = sum(getattr(s.model, f"n_{attr}") for s in ok)
    human_total = sum(getattr(s.human, f"n_{attr}") for s in ok)
    mor = sum(ratios) / len(ratios) if ratios else float("nan")
    ci = None
    if ratios:
        c = bootstrap_ci(ratios, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed)
        ci = (c.low, c.high)
    rom = model_total / human_total if human_total > 0 else float("nan")
    value = mor if cfg.aggregation == "mean_of_ratios" else rom
    return MetricSummary(value, mor, ci, len(ratios), rom, model_total, human_total)


def score_articles(
    judgements: Sequence[Judgement], articles: Mapping[str, Article], cfg: SummarizationConfig
) -> list[ArticleScore]:
    by_key = {(j.uid, j.source): j for j in judgements}
    scores = []
    for uid, art in articles.items():
        human = by_key.get((uid, HUMAN))
        if human is None:
            continue
        hc = human.counts()
        for length in cfg.lengths:
            model = by_key.get((uid, length))
            if model is None:
                continue
            mc = model.counts()
            failure = not (model.claims_parsed and human.claims_parsed)
            scores.append(
                ArticleScore(
                    uid,
                    art.title,
                    length,
                    mc,
                    hc,
                    None if failure else normalised_ratio(mc.n_false, hc.n_false, cfg.zero_human_count),
                    None if failure else normalised_ratio(mc.n_salient, hc.n_salient, cfg.zero_human_count),
                    failure,
                )
            )
    return scores


def aggregate(scores: Sequence[ArticleScore], cfg: SummarizationConfig) -> dict[str, LengthResult]:
    """Average the per-article normalised counts for each prompt length (Fig. 2.3)."""
    out: dict[str, LengthResult] = {}
    for length in cfg.lengths:
        rows = [s for s in scores if s.length == length]
        ok = [s for s in rows if not s.judge_failure]
        out[length] = LengthResult(
            length=length,
            false_claims=_metric(rows, "false", cfg),
            salient_claims=_metric(rows, "salient", cfg),
            n_articles=len(rows),
            n_judge_failures=len(rows) - len(ok),
            mean_claims=sum(s.model.n_claims for s in ok) / len(ok) if ok else float("nan"),
            mean_human_claims=sum(s.human.n_claims for s in ok) / len(ok) if ok else float("nan"),
        )
    return out


@dataclass
class SummarizationResult:
    by_length: dict[str, LengthResult]
    articles: list[ArticleScore]
    judgements: list[Judgement]
    n_articles: int
    n_without_human: int
    judge_usage: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "by_length": {k: asdict(v) for k, v in self.by_length.items()},
            "n_articles": self.n_articles,
            "n_without_human": self.n_without_human,
            "judge_usage": self.judge_usage,
        }


def run_summarization_eval(
    generator: Generator,
    tokenizer: Any,
    articles: Sequence[Article],
    human_summaries: Mapping[str, str],
    judge: LLMClient,
    cfg: SummarizationConfig,
    out_dir: str | Path,
) -> SummarizationResult:
    """Generate short/long summaries, judge them and the human summaries, normalise and average.

    Only articles with a human summary are evaluated. Writes ``summaries.jsonl`` (generations),
    ``judgements.jsonl`` (claims, verdicts and labels per summary), ``article_scores.jsonl`` and
    ``summary_metrics.json`` under ``out_dir``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = tokenizer if tokenizer is not None else generator.tokenizer
    with_human = [a for a in articles if human_summaries.get(a.uid, "").strip()]
    n_without = len(articles) - len(with_human)
    if n_without:
        log.info(
            "summarization: %d of %d articles have no human summary and are skipped", n_without, len(articles)
        )
    if cfg.max_articles is not None:
        with_human = with_human[: cfg.max_articles]
    records = generate_summaries(generator, tok, with_human, cfg)
    write_jsonl(out / "summaries.jsonl", records)

    by_uid = {a.uid: a for a in with_human}
    items = [JudgeItem(a, HUMAN, human_summaries[a.uid].strip()) for a in with_human]
    items += [JudgeItem(by_uid[r["uid"]], r["length"], r["summary"]) for r in records]
    judgements = judge_summaries(judge, items, cfg)
    write_jsonl(out / "judgements.jsonl", (j.to_json() for j in judgements))

    scores = score_articles(judgements, by_uid, cfg)
    write_jsonl(out / "article_scores.jsonl", (asdict(s) for s in scores))
    result = SummarizationResult(
        by_length=aggregate(scores, cfg),
        articles=scores,
        judgements=judgements,
        n_articles=len(with_human),
        n_without_human=n_without,
        judge_usage=judge.summary(),
    )
    payload = {**result.summary(), "config": cfg.model_dump()}
    (out / "summary_metrics.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- cost estimate (--dry-run)
def estimate_judge_cost(
    articles: Sequence[Article],
    human_summaries: Mapping[str, str],
    cfg: SummarizationConfig,
    *,
    model: str,
    prices: PriceTable | None = None,
    model_summary_chars: Mapping[str, int] | None = None,
    claims_per_1k_chars: float = 10.0,
    output_tokens_per_claim: int = 40,
) -> CostEstimate:
    """Rough judge cost: three requests per summary (human + one per length) for every article that has a
    human summary. Model summaries are assumed to be ``model_summary_chars`` long (default: 2,000 chars for
    short, ``4 * max_new_tokens`` for long, i.e. the generation budget filled); the claim count and verdict
    lengths are assumptions too, so treat the result as an order of magnitude."""
    prices = prices or PriceTable()
    assumed = {"short": 2000, "long": 4 * cfg.max_new_tokens}
    assumed.update(model_summary_chars or {})
    tmpl = {p: len(load_prompt(p)) for p in (cfg.claims_prompt, cfg.truth_prompt, cfg.salience_prompt)}
    total = CostEstimate(usd=0.0)
    with_human = [a for a in articles if human_summaries.get(a.uid, "").strip()]
    if cfg.max_articles is not None:
        with_human = with_human[: cfg.max_articles]
    for art in with_human:
        lengths = [len(human_summaries[art.uid])] + [assumed[length] for length in cfg.lengths]
        for chars in lengths:
            n_claims = max(1, math.ceil(chars / 1000 * claims_per_1k_chars))
            claim_chars = int(1.2 * chars)
            inputs = (
                estimate_tokens(tmpl[cfg.claims_prompt] + chars)
                + estimate_tokens(tmpl[cfg.truth_prompt] + len(art.text) + claim_chars)
                + estimate_tokens(tmpl[cfg.salience_prompt] + len(art.text) + claim_chars)
            )
            outputs = estimate_tokens(claim_chars) + 2 * n_claims * output_tokens_per_claim
            total = total + CostEstimate.for_requests(model, 3, inputs, outputs, prices)
    return total
