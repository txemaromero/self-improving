"""Latent-concept analysis of (real, synthesized) document pairs (§3.6.1, App. B.2.1).

§3.6.1 reads synthesizer-tuning as posterior inference of a latent concept c shared by d1 and d2 and checks
it "post-hoc ... by prompting an LM to identify the shared concepts between the synthesized document and
its seed" (Table 3.4, memoria.txt L2678-2681). App. B.2.1 then classifies the inferred concepts by
*domain* (Table B.2) and *type* (Table B.3), and the d1 → d2 differences by *relation* (Table B.4).

Steps implemented here:

1. :func:`infer_concepts`: the thesis' prompt (``concept_analysis_thesis``, B.2.1, verbatim) on each
   (doc1 = real seed, doc2 = synthesized) pair. It takes both documents (DECISIONS D-SBP-4) and answers
   ``<doc1_summary>``, ``<concept_c>`` and ``<doc2_summary>``, each asked to be at most 10 words
   (the number of answers over the limit is reported, not enforced).
2. :func:`classify_concepts`: domain and type of each concept (``concept_domain_v1``,
   ``concept_type_v1``; designed, D-SBP-3). Input: the concept plus both summaries for context.
3. :func:`classify_relations`: relation category of each pair from the two summaries and the concept
   (``relation_v1``; designed), with a free-text ``Relation:`` line shaped like Table B.4's examples.
4. :func:`frequency_table`: shares per category. The thesis gives only the top five rows of each table and
   their shares do not add up to 100%, so the full taxonomies are unknown: the label sets are the thesis'
   categories plus the examples named in the text plus ``Other``, and only the listed categories can be
   compared with the thesis' percentages. The thesis does not give the number of pairs analysed; the
   default sample is 1,000.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.llm import CostEstimate, LLMClient, PriceTable
from csia.sbp.analysis.judges import (
    JudgeSettings,
    estimate_judge_cost,
    parse_verdict,
    run_judge,
    run_sync,
    sample_indices,
)

Pair = tuple[str, str]

#: Table B.2 rows, plus "Science" (L5123-5124) and "Other".
CONCEPT_DOMAINS = ("Culture", "Health", "Technology", "Politics", "Psychology", "Science", "Other")
#: Table B.3 rows, plus "Theory" and "Symbol" (L5124-5125) and "Other".
CONCEPT_TYPES = ("Method", "Event", "Comparison", "Analysis", "Phenomenon", "Theory", "Symbol", "Other")
#: Table B.4 rows ("Scope relation", ...), plus "Other".
RELATIONS = ("Scope", "Perspectival", "Functional", "Causal", "Contrastive", "Other")
WORD_LIMIT = 10  # "LESS OR EQUAL TO 10 WORDS" (B.2.1 prompt)


class ConceptConfig(StrictModel):
    sample_size: int | None = Field(default=1000, gt=0)  # not given in the thesis
    concept_prompt: str = "concept_analysis_thesis.txt"  # App. B.2.1, literal
    domain_prompt: str = "concept_domain_v1.txt"
    type_prompt: str = "concept_type_v1.txt"
    relation_prompt: str = "relation_v1.txt"
    classify: bool = True  # domains, types and relations (steps 2-3)
    judge: JudgeSettings = Field(default_factory=JudgeSettings)
    seed: int = 0


@dataclass(frozen=True)
class ConceptAnswer:
    doc1_summary: str
    concept: str
    doc2_summary: str

    def over_word_limit(self) -> bool:
        return any(len(x.split()) > WORD_LIMIT for x in (self.doc1_summary, self.concept, self.doc2_summary))


_TAG = {
    name: re.compile(rf"<\s*{name}\s*>(.*?)<\s*/\s*{name}\s*>", re.DOTALL | re.IGNORECASE)
    for name in ("doc1_summary", "concept_c", "doc2_summary")
}


def parse_concept_answer(text: str) -> ConceptAnswer | None:
    """The three tagged fields of the B.2.1 answer (last occurrence of each); ``None`` if any is missing
    or empty."""
    values = []
    for name in ("doc1_summary", "concept_c", "doc2_summary"):
        found = _TAG[name].findall(text)
        value = " ".join(found[-1].split()) if found else ""
        if not value:
            return None
        values.append(value)
    return ConceptAnswer(*values)


_RELATION_LINE = re.compile(r"^[\s*_`]*relation[\s*_`]*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def parse_relation(text: str) -> tuple[str, str] | None:
    """(category, ``Relation:`` description or "") from a ``relation_v1`` answer; category labels may be
    written with or without the word "relation" ("Scope" or "Scope relation")."""
    label = parse_verdict(text, RELATIONS)
    if label is None:
        return None
    lines = _RELATION_LINE.findall(text)
    return label, (lines[-1] if lines else "")


@dataclass
class ConceptRecord:
    index: int  # position in the input pair list
    answer: ConceptAnswer | None
    domain: str | None = None
    concept_type: str | None = None
    relation: str | None = None
    relation_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["answer"] = None if self.answer is None else asdict(self.answer)
        return out


@dataclass(frozen=True)
class FrequencyRow:
    category: str
    count: int
    fraction: float


def frequency_table(labels: Sequence[str | None], categories: Sequence[str]) -> list[FrequencyRow]:
    """Share of each category among the classified items (``None`` = unparsed, excluded), sorted by
    count (descending), then by the category order."""
    counts = Counter(lab for lab in labels if lab is not None)
    total = sum(counts.values())
    order = {c: i for i, c in enumerate(categories)}
    rows = [FrequencyRow(c, counts.get(c, 0), counts.get(c, 0) / total if total else 0.0) for c in categories]
    return sorted(rows, key=lambda r: (-r.count, order[r.category]))


@dataclass
class ConceptAnalysis:
    records: list[ConceptRecord]
    n_pairs: int
    n_unparsed: int
    n_over_word_limit: int
    domains: list[FrequencyRow] = field(default_factory=list)
    types: list[FrequencyRow] = field(default_factory=list)
    relations: list[FrequencyRow] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_pairs": self.n_pairs,
            "n_unparsed": self.n_unparsed,
            "n_over_word_limit": self.n_over_word_limit,
            "domains": [asdict(r) for r in self.domains],
            "types": [asdict(r) for r in self.types],
            "relations": [asdict(r) for r in self.relations],
            "records": [r.to_dict() for r in self.records],
        }

    def to_markdown(self, *, examples: int = 10) -> str:
        """Table 3.4-style examples and Tables B.2-B.4-style shares (measured values only)."""
        lines = [
            "| Real document summary | Concepts | Synthesized document summary |",
            "|---|---|---|",
        ]
        shown = [r.answer for r in self.records if r.answer is not None][:examples]
        lines += [f"| {a.doc1_summary} | {a.concept} | {a.doc2_summary} |" for a in shown]
        for title, rows in (
            ("Concept domains", self.domains),
            ("Concept types", self.types),
            ("Relation categories", self.relations),
        ):
            if rows:
                lines += ["", f"| {title} | n | share |", "|---|---|---|"]
                lines += [f"| {r.category} | {r.count} | {100 * r.fraction:.2f}% |" for r in rows]
        return "\n".join(lines) + "\n"


async def infer_concepts(
    client: LLMClient, pairs: Sequence[Pair], cfg: ConceptConfig
) -> list[ConceptAnswer | None]:
    """B.2.1 prompt on every (real d1, synthesized d2) pair (no sampling here)."""
    items = [{"real_document": d1, "synthesized_document": d2} for d1, d2 in pairs]
    outcomes = await run_judge(
        client, cfg.concept_prompt, items, parse_concept_answer, cfg.judge, tag="sbp/concepts/infer"
    )
    return [o.value for o in outcomes]


def _classify_items(answers: Sequence[ConceptAnswer]) -> list[dict[str, str]]:
    return [
        {"concept": a.concept, "doc1_summary": a.doc1_summary, "doc2_summary": a.doc2_summary}
        for a in answers
    ]


async def classify_concepts(
    client: LLMClient, answers: Sequence[ConceptAnswer], cfg: ConceptConfig
) -> tuple[list[str | None], list[str | None]]:
    """(domain, type) of each concept (Tables B.2 and B.3)."""
    items = _classify_items(answers)
    domains = await run_judge(
        client,
        cfg.domain_prompt,
        items,
        lambda t: parse_verdict(t, CONCEPT_DOMAINS),
        cfg.judge,
        tag="sbp/concepts/domain",
    )
    types = await run_judge(
        client,
        cfg.type_prompt,
        items,
        lambda t: parse_verdict(t, CONCEPT_TYPES),
        cfg.judge,
        tag="sbp/concepts/type",
    )
    return [o.value for o in domains], [o.value for o in types]


async def classify_relations(
    client: LLMClient, answers: Sequence[ConceptAnswer], cfg: ConceptConfig
) -> list[tuple[str, str] | None]:
    """(category, description) of each d1 → d2 relation (Table B.4)."""
    outcomes = await run_judge(
        client,
        cfg.relation_prompt,
        _classify_items(answers),
        parse_relation,
        cfg.judge,
        tag="sbp/concepts/relation",
    )
    return [o.value for o in outcomes]


async def analyze_concepts(client: LLMClient, pairs: Sequence[Pair], cfg: ConceptConfig) -> ConceptAnalysis:
    """Sample pairs, infer their concepts and (optionally) classify them; frequency tables included."""
    idx = sample_indices(len(pairs), cfg.sample_size, cfg.seed)
    answers = await infer_concepts(client, [pairs[i] for i in idx], cfg)
    records = [ConceptRecord(i, a) for i, a in zip(idx, answers, strict=True)]
    parsed = [r for r in records if r.answer is not None]
    result = ConceptAnalysis(
        records=records,
        n_pairs=len(records),
        n_unparsed=len(records) - len(parsed),
        n_over_word_limit=sum(r.answer.over_word_limit() for r in parsed if r.answer is not None),
    )
    if cfg.classify and parsed:
        good = [r.answer for r in parsed if r.answer is not None]
        domains, types = await classify_concepts(client, good, cfg)
        relations = await classify_relations(client, good, cfg)
        for rec, dom, typ, rel in zip(parsed, domains, types, relations, strict=True):
            rec.domain, rec.concept_type = dom, typ
            if rel is not None:
                rec.relation, rec.relation_text = rel
        result.domains = frequency_table([r.domain for r in parsed], CONCEPT_DOMAINS)
        result.types = frequency_table([r.concept_type for r in parsed], CONCEPT_TYPES)
        result.relations = frequency_table([r.relation for r in parsed], RELATIONS)
    return result


def analyze_concepts_sync(client: LLMClient, pairs: Sequence[Pair], cfg: ConceptConfig) -> ConceptAnalysis:
    return run_sync(analyze_concepts(client, pairs, cfg))


def estimate_concepts_cost(
    pairs: Sequence[Pair],
    cfg: ConceptConfig,
    *,
    model: str,
    prices: PriceTable | None = None,
    expected_output_tokens: int | None = None,
    summary_chars: int = 80,
) -> CostEstimate:
    """Concept inference on the sampled pairs plus, when ``cfg.classify``, three classification requests
    per pair whose summaries are assumed to be ``summary_chars`` long."""
    idx = sample_indices(len(pairs), cfg.sample_size, cfg.seed)
    items = [{"real_document": pairs[i][0], "synthesized_document": pairs[i][1]} for i in idx]
    total = estimate_judge_cost(
        cfg.concept_prompt,
        items,
        cfg.judge,
        model=model,
        prices=prices,
        expected_output_tokens=expected_output_tokens,
    )
    if cfg.classify:
        filler = "x" * summary_chars
        cls_items: Sequence[Mapping[str, str]] = [
            {"concept": filler, "doc1_summary": filler, "doc2_summary": filler}
        ] * len(idx)
        for prompt in (cfg.domain_prompt, cfg.type_prompt, cfg.relation_prompt):
            total = total + estimate_judge_cost(
                prompt,
                cls_items,
                cfg.judge,
                model=model,
                prices=prices,
                expected_output_tokens=expected_output_tokens,
            )
    return total
