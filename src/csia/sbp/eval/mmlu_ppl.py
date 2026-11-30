"""Five-shot MMLU *perplexity* (§3.4.1, Table 3.2 "Five-shot MMLU").

"Although MMLU is more commonly used as a QA benchmark, we find that evaluating MMLU accuracy for weak
models yields a highly non-smooth readout. As a result, for each MMLU test question, we prepend the question
with a 5-shot example of QA pairs and postpend it with the correct answer. Then, we treat each such sample
as a text corpus and evaluate LM's perplexity on such a text sample." (memoria.txt L2294-2298)

So the perplexity is over the **whole text** (five solved examples + the question + its correct answer),
not over the answer alone: each test question yields one text, and the texts are scored with
:func:`csia.sbp.eval.perplexity.evaluate_perplexity` (per-token, corpus-level by default; the mean of
per-sample perplexities is reported too, D-SBP-7).

Left open by the thesis, and chosen here (configurable):

* the five examples: the ``dev`` split of the same subject (MMLU ships exactly five dev questions per
  subject for 5-shot evaluation; Hendrycks et al., 2021), in dataset order;
* the text format: Hendrycks et al.'s ("The following are multiple choice questions (with answers) about
  {subject}." then, per question, the question, the four options "A. ..." to "D. ..." and
  "Answer: <letter>"), so the "QA pairs" include the options and the answer is the letter
  (``answer_format``: ``letter`` | ``text`` | ``letter_and_text``; ``include_header``).

Data: HF ``cais/mmlu`` (config ``all``; fields ``question``, ``subject``, ``choices``, ``answer``), or a local
JSON/JSONL file with the same fields; :func:`synthetic_mmlu_items` for ``smoke``.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.sbp.eval.perplexity import PerplexityConfig, PerplexityResult, evaluate_perplexity

MMLU_HF_ID = "cais/mmlu"
LETTERS = "ABCD"


@dataclass(frozen=True)
class MMLUItem:
    subject: str
    question: str
    choices: tuple[str, ...]
    answer: int  # index into choices

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> MMLUItem:
        answer = rec["answer"]
        if isinstance(answer, str):
            answer = LETTERS.index(answer.strip().upper())
        return cls(str(rec.get("subject", "")), str(rec["question"]), tuple(rec["choices"]), int(answer))


class MMLUPplConfig(StrictModel):
    k_shot: int = Field(default=5, ge=0)  # "a 5-shot example of QA pairs" (§3.4.1)
    answer_format: Literal["letter", "text", "letter_and_text"] = "letter"
    include_header: bool = True
    perplexity: PerplexityConfig = Field(default_factory=PerplexityConfig)


def format_subject(subject: str) -> str:
    return subject.replace("_", " ").strip()


def format_example(item: MMLUItem, *, answer_format: str = "letter", with_answer: bool = True) -> str:
    """One question in Hendrycks et al.'s format, ending with the answer when ``with_answer``."""
    lines = [item.question.strip()]
    lines += [f"{LETTERS[i]}. {c}" for i, c in enumerate(item.choices)]
    if not with_answer:
        return "\n".join([*lines, "Answer:"])
    letter, text = LETTERS[item.answer], item.choices[item.answer]
    answer = {"letter": letter, "text": text, "letter_and_text": f"{letter}. {text}"}[answer_format]
    return "\n".join([*lines, f"Answer: {answer}"])


def build_mmlu_ppl_text(item: MMLUItem, shots: Sequence[MMLUItem], cfg: MMLUPplConfig) -> str:
    """Header + ``k`` solved examples + the test question + its correct answer (§3.4.1)."""
    parts = []
    if cfg.include_header:
        parts.append(
            f"The following are multiple choice questions (with answers) about {format_subject(item.subject)}."
        )
    parts += [format_example(s, answer_format=cfg.answer_format) for s in shots[: cfg.k_shot]]
    parts.append(format_example(item, answer_format=cfg.answer_format))
    return "\n\n".join(parts)


def mmlu_ppl_texts(
    test_items: Sequence[MMLUItem], dev_items: Sequence[MMLUItem], cfg: MMLUPplConfig
) -> list[str]:
    """One text per test question, with the first ``k_shot`` dev questions of its subject as examples."""
    by_subject: dict[str, list[MMLUItem]] = defaultdict(list)
    for d in dev_items:
        by_subject[d.subject].append(d)
    texts = []
    for item in test_items:
        shots = by_subject.get(item.subject, [])
        if len(shots) < cfg.k_shot:
            raise ValueError(
                f"subject {item.subject!r} has {len(shots)} dev examples, {cfg.k_shot} needed for k-shot"
            )
        texts.append(build_mmlu_ppl_text(item, shots, cfg))
    return texts


def evaluate_mmlu_ppl(
    model: Any,
    tokenizer: Any,
    test_items: Sequence[MMLUItem],
    dev_items: Sequence[MMLUItem],
    cfg: MMLUPplConfig | None = None,
) -> PerplexityResult:
    """Perplexity of the whole k-shot texts (headline: per-token, corpus-level; see D-SBP-7)."""
    cfg = cfg or MMLUPplConfig()
    result = evaluate_perplexity(model, tokenizer, mmlu_ppl_texts(test_items, dev_items, cfg), cfg.perplexity)
    result.normalisation.update(
        {
            "mmlu_text": "k-shot examples + question + correct answer, whole text scored (§3.4.1)",
            "k_shot": cfg.k_shot,
            "answer_format": cfg.answer_format,
            "include_header": cfg.include_header,
        }
    )
    return result


def load_mmlu(path: str | Path | None = None, *, split: str = "test", config: str = "all") -> list[MMLUItem]:
    """MMLU items from a local ``.json``/``.jsonl`` file with ``cais/mmlu`` fields, or (``path=None``) from
    the HF hub with ``datasets`` (needs network access to huggingface.co)."""
    if path is not None:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        records = (
            json.loads(text)
            if p.suffix == ".json"
            else [json.loads(x) for x in text.splitlines() if x.strip()]
        )
        return [MMLUItem.from_record(r) for r in records]
    from datasets import load_dataset

    ds = load_dataset(MMLU_HF_ID, config, split=split)
    return [MMLUItem.from_record(dict(r)) for r in ds]


_SYN_SUBJECTS = ("elementary_mathematics", "high_school_geography")
_COUNTRIES = (
    ("France", "Paris"),
    ("Italy", "Rome"),
    ("Spain", "Madrid"),
    ("Japan", "Tokyo"),
    ("Egypt", "Cairo"),
    ("Peru", "Lima"),
    ("Kenya", "Nairobi"),
    ("Chile", "Santiago"),
)


def synthetic_mmlu_items(n: int, seed: int, *, subjects: Sequence[str] = _SYN_SUBJECTS) -> list[MMLUItem]:
    """Deterministic four-option questions (arithmetic and capitals) for ``smoke`` runs and tests."""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        subject = subjects[i % len(subjects)]
        if "math" in subject:
            a, b = rng.randint(2, 40), rng.randint(2, 40)
            correct = str(a + b)
            wrong = {str(a + b + d) for d in (-2, -1, 1, 2, 10)} - {correct}
            question = f"What is {a} + {b}?"
        else:
            country, capital = rng.choice(_COUNTRIES)
            correct = capital
            wrong = {c for _, c in _COUNTRIES if c != capital}
            question = f"What is the capital of {country}?"
        options = [*rng.sample(sorted(wrong), 3), correct]
        rng.shuffle(options)
        items.append(MMLUItem(subject, question, tuple(options), options.index(correct)))
    return items
