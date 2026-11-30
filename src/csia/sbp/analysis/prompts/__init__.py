"""Versioned LM-as-judge prompts for the SBP analyses (§3.5.2, §3.6, App. B.2).

Literal prompts from the thesis
-------------------------------
Source: Z. Yang, *Continually Self-Improving AI*, PhD thesis, Stanford University, 2026 (arXiv:2603.18073,
CC BY 3.0), App. B.2. Reproduced with attribution; transcribed in docs/verification/sbp.md (d) D.1/D.2 and
checked against the rendered PDF (PyMuPDF, monospace SFTT0800 spans on PDF page indices 121-122 and
124-125).

* ``concept_analysis_thesis.txt``: "Document summarize and concept analysis instructions" (App. B.2.1,
  memoria.txt L5220-5272). Placeholders ``{real_document}`` and ``{synthesized_document}``: the prompt
  takes both documents of a pair (DECISIONS D-SBP-4).
* ``factuality_thesis.txt``: "Factuality detection instructions" (App. B.2.2, L5382-5410). Placeholder
  ``{document}``; the three answers map to the bins of Table B.5.

Wording is the thesis' word for word, typos included ("LESS OR EQUAL TO", "seeks for advice",
"express disapproval"). Typography, which the thesis cannot settle, is ours:

* line breaks *inside* a paragraph are dropped. They are the code box's automatic wrapping: a greedy word
  wrap of the joined paragraphs at exactly 94 monospace columns reproduces every rendered line break,
  including the closing tags ``</doc1_summary>`` and ``</doc2_summary>`` that the box pushes onto lines of
  their own in Example 2. Blank lines between paragraphs and the line structure of the tag and example
  blocks are kept;
* the apostrophe of "document's" is ASCII; the PDF renders it as U+2019, which is how LaTeX typesets an
  ASCII ``'`` in a typewriter font;
* the blank line between ``<not well defined></not well defined>`` and the next "If ..." paragraph falls
  on a page break in the PDF; it is kept by analogy with the other "If ..." paragraphs.

No official SBP repository exists to settle these points: B.2.3 refers to "the code repository" without a
URL (L5418), and a GitHub repository and code search on 2026-11-27 found none.

Designed prompts (``*_v1.txt``; DECISIONS D-SBP-3)
-----------------------------------------------------------------------
The thesis does not print the mideval prompts (B.2.3: "Full evaluation prompts are available in the code
repository"), nor the Repetition, Pair-irrelevance and Pair-copying prompts that §3.5.2 says are in B.2.3
(L2507), nor the classification prompts behind Tables B.2-B.4. Each one below operationalises the
thesis' own definition, quoted or closely paraphrased:

* ``mideval_relevance_v1.txt``: Pair-relevance, "whether the seed and synthesized documents share the
  same topic, entity, or event" (B.2.3, L5416). Verdicts ``RELEVANT`` / ``IRRELEVANT``.
* ``mideval_novelty_v1.txt``: Pair-novelty, "whether the synthesized content differs substantively from
  near-duplicates" (B.2.3, L5417). Verdicts ``NOVEL`` / ``NEAR-DUPLICATE``; the rate of ``NOVEL`` is
  ``1 - copy rate`` (DECISIONS D-SBP-5). "Substantively" is broader than §3.5.2's near-duplicate
  definition: a light rewording of d1 counts as a near-duplicate here.
* ``repetition_v1.txt``: Repetition (§3.5.2, "too many repeated sentences or patterns", L2487) and its
  complement Non-repetition (B.2.3, "absence of repeated sentence patterns in the output", L5418).
  Verdicts ``REPETITIVE`` / ``NOT REPETITIVE``. Natural repetition (refrains, repeated headings, the topic
  name) is spelled out as not repetitive so that real web text is not flagged.
* ``pair_irrelevance_v1.txt``: Pair-irrelevance, "relevant to d1 if they pertain to the same topic,
  event, entity, person, place, or object" (§3.5.2, L2499). Verdicts ``RELEVANT`` / ``IRRELEVANT``.
* ``pair_copying_v1.txt``: Pair-copying, "near-duplicates if they are almost identical, except for some
  extra white spaces, line breaks, or punctuation" (§3.5.2, L2503). Verdicts ``NEAR-DUPLICATE`` /
  ``NOT NEAR-DUPLICATE``.
* ``concept_domain_v1.txt``, ``concept_type_v1.txt``, ``relation_v1.txt``: Tables B.2, B.3 and B.4. The
  thesis lists only the top five categories of each taxonomy (their shares do not add up to 100%), so
  each list is the thesis' categories, plus the examples the text gives ("science" as a domain, "theory"
  and "symbol" as types, L5123-5125), plus ``Other``. The examples of each category are the thesis'
  own, copied from the tables; the one-line descriptions are ours. The relation prompt also asks for a
  ``Relation:`` line shaped like Table B.4's examples.

Shared design of the designed prompts:

1. The first line states the task in one sentence that is unique to the prompt, so MockLLM responders
   (:mod:`csia.sbp.analysis.judge_mock`) and logs can identify it.
2. The judged text sits in XML-like blocks (``<doc1>``, ``<doc2>``, ``<document>``, ``<concept>``,
   ``<doc1_summary>``, ``<doc2_summary>``), and the judge is told the text is noisy web text that may be
   cut off, so truncation (``JudgeSettings.max_doc_chars``) is not read as a defect.
3. One criterion per prompt, with an explicit "ignore quality/factuality/length" so the binary metrics of
   Table 3.3 stay separate from each other.
4. The answer is exactly two lines: a one-sentence ``Reason:`` (or ``Relation:``) and a final
   machine-parseable ``Verdict: <LABEL>`` from a closed label set. The short rationale before the label
   tends to make the label more reliable; :func:`csia.sbp.analysis.judges.parse_verdict` reads the last
   ``Verdict:`` line, tolerating case, Markdown emphasis, quotes and trailing punctuation, and the caller
   re-samples (new ``sample_index``) when no valid label is found.

Placeholders are ``{name}`` and are substituted in a single pass by :func:`fill_prompt`, so braces inside
documents are left untouched. A change of wording means a new version file (``_v2``), never an in-place
edit.
"""

from __future__ import annotations

import re
from importlib.resources import files

#: The two prompts printed in the thesis (App. B.2.1 and B.2.2), reproduced word for word.
LITERAL_PROMPTS = ("concept_analysis_thesis.txt", "factuality_thesis.txt")
#: Prompts designed for this project (DECISIONS D-SBP-3).
DESIGNED_PROMPTS = (
    "mideval_relevance_v1.txt",
    "mideval_novelty_v1.txt",
    "repetition_v1.txt",
    "pair_irrelevance_v1.txt",
    "pair_copying_v1.txt",
    "concept_domain_v1.txt",
    "concept_type_v1.txt",
    "relation_v1.txt",
)

_PLACEHOLDER = re.compile(r"\{([a-z0-9_]+)\}")


def load_prompt(name: str) -> str:
    """Prompt template ``name`` (a file in this package), without the file's final newline."""
    text = files(__package__).joinpath(name).read_text(encoding="utf-8")
    return text[:-1] if text.endswith("\n") else text


def placeholders(template: str) -> set[str]:
    return set(_PLACEHOLDER.findall(template))


def fill_prompt(template: str, **fields: str) -> str:
    """Single-pass ``{name}`` substitution; every placeholder of the template must be given."""
    missing = placeholders(template) - set(fields)
    if missing:
        raise KeyError(f"missing prompt fields: {sorted(missing)}")
    return _PLACEHOLDER.sub(lambda m: fields[m.group(1)], template)
