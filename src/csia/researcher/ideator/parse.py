"""Extracting ideas from ideator outputs (App. C.1, C.2.1).

"When sampling, models generate a thinking trace followed by the natural language idea and a brief
description of code changes needed for implementation" (L3422–3424); only "the extracted ideas" reach the
executor, "excluding the thinking trace" (App. C.2.1, L7138–7140). The executor receives both fields, as
in the C.1.2 example (verification/researcher.md §8.4).

The parser is deliberately lenient about markup the models add (bold markers, numbering, ``Idea 3:``
headings, ``<think>`` blocks) and strict about the two field names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_THINK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_MARK = r"[\s>*_#`]*"
_EXPERIMENT = re.compile(
    rf"^{_MARK}(?:\d+[.)]\s*)?{_MARK}\[\s*Experiment\s*\]{_MARK}:?", re.IGNORECASE | re.MULTILINE
)
_CODE = re.compile(rf"^{_MARK}\[\s*Code Changes\s*\]{_MARK}:?", re.IGNORECASE | re.MULTILINE)
_TRAILER = re.compile(
    r"\n\s*(?:#{1,6}\s*)?(?:\*\*)?\s*(?:Idea|Proposal)\s*\d+\b.*$", re.IGNORECASE | re.DOTALL
)
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class Idea:
    experiment: str
    code_changes: str

    @property
    def text(self) -> str:
        """What the executor receives (App. C.1.2 shows both fields)."""
        return f"[Experiment] {self.experiment}\n[Code Changes] {self.code_changes}"

    def key(self) -> str:
        """Normalised experiment text, for de-duplication."""
        return _WS.sub(" ", self.experiment.lower()).strip()


def _clean(s: str) -> str:
    s = _TRAILER.sub("", s.strip())
    s = re.sub(r"^\*+|\*+$", "", s.strip())
    return s.strip()


def parse_ideas(text: str) -> list[Idea]:
    """All well-formed ideas in an ideator response, in order (thinking trace and preamble dropped)."""
    body = _THINK.sub("", text)
    starts = [m for m in _EXPERIMENT.finditer(body)]
    ideas: list[Idea] = []
    for k, m in enumerate(starts):
        end = starts[k + 1].start() if k + 1 < len(starts) else len(body)
        chunk = body[m.end() : end]
        cm = _CODE.search(chunk)
        if cm is None:
            continue
        experiment = _clean(chunk[: cm.start()])
        code = _clean(chunk[cm.end() :])
        if experiment and code:
            ideas.append(Idea(experiment, code))
    return ideas


def parse_idea_text(text: str) -> Idea | None:
    """The single idea in an executor-facing idea string (``Idea.text``)."""
    got = parse_ideas(text)
    return got[0] if got else None
