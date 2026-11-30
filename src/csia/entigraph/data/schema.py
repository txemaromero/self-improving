"""Article / question records shared by every EntiGraph corpus (QuALITY, Coursera, generic, fixture).

Formatting follows the official implementation (``tasks/quality.py`` of
github.com/ZitongYang/Synthetic_Continued_Pretraining, Apache-2.0), see DECISIONS D-EG-3.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from csia.core.repro import derive_seed


def format_name(name: str) -> str:
    """``"Lastname, Firstname"`` → ``"Firstname Lastname"`` (official ``format_name``)."""
    parts = name.split(",")
    if len(parts) == 2:
        return parts[1].strip() + " " + parts[0].strip()
    return name.strip()


def uncapitalize_first(s: str) -> str:
    return s[:1].lower() + s[1:]


@dataclass(frozen=True)
class Question:
    uid: str
    statement: str
    options: tuple[str, ...]
    answer: str  # letter(s), e.g. "C" (QuALITY) or "BD" (Coursera, several correct choices)
    difficult: bool = False

    @property
    def letters(self) -> str:
        return "".join(chr(65 + i) for i in range(len(self.options)))

    @property
    def answer_set(self) -> frozenset[str]:
        return frozenset(self.answer)

    def formatted_choices(self) -> str:
        return "".join(f"{chr(65 + i)}. {opt}\n" for i, opt in enumerate(self.options))

    def to_json(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "statement": self.statement,
            "options": list(self.options),
            "answer": self.answer,
            "difficult": self.difficult,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Question:
        return cls(
            d["uid"], d["statement"], tuple(d["options"]), d["answer"], bool(d.get("difficult", False))
        )


@dataclass
class Article:
    title: str
    author: str
    year: str
    text: str
    topic: str = ""
    questions: list[Question] = field(default_factory=list)

    @property
    def uid(self) -> str:
        return f"{self.title} by {self.author}"

    @property
    def content(self) -> str:
        """Article as given to the synthesis LM (official ``QuALITYArticle.content``)."""
        return f'"{self.title}", {format_name(self.author)}, {self.year}.\n {self.text}'

    @property
    def context_prefix(self) -> str:
        """Contextualization of questions (§2.3, DECISIONS D-EG-3)."""
        return f'In the context of "{self.title}", written by {format_name(self.author)} in {self.year},'

    def contextualized(self, q: Question) -> str:
        return f"{self.context_prefix} {uncapitalize_first(q.statement)} There is only one correct choice."

    def to_json(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "author": self.author,
            "year": self.year,
            "topic": self.topic,
            "text": self.text,
            "questions": [q.to_json() for q in self.questions],
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Article:
        return cls(
            title=d["title"],
            author=d.get("author", ""),
            year=str(d.get("year", "")),
            text=d["text"],
            topic=d.get("topic", ""),
            questions=[Question.from_json(q) for q in d.get("questions", [])],
        )


@dataclass
class Corpus:
    name: str
    articles: list[Article]

    def __len__(self) -> int:
        return len(self.articles)

    def __iter__(self) -> Iterator[Article]:
        return iter(self.articles)

    def questions(self) -> list[tuple[Article, Question]]:
        return [(a, q) for a in self.articles for q in a.questions]

    def n_questions(self) -> int:
        return sum(len(a.questions) for a in self.articles)

    def split_questions(self, validation_fraction: float, seed: int) -> tuple[set[str], set[str]]:
        """Question uids for (validation, test). DECISIONS D-EG-7: validation is a seeded random subset
        used only for hyperparameter tuning (Raw CPT, RAG); test is the rest."""
        uids = sorted(q.uid for _, q in self.questions())
        rng = random.Random(derive_seed(seed, "qa-validation-split", self.name))
        rng.shuffle(uids)
        n_val = round(validation_fraction * len(uids))
        return set(uids[:n_val]), set(uids[n_val:])

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="\n") as fh:
            for a in self.articles:
                fh.write(json.dumps(a.to_json(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str | Path, name: str | None = None) -> Corpus:
        p = Path(path)
        with p.open(encoding="utf-8") as fh:
            arts = [Article.from_json(json.loads(line)) for line in fh if line.strip()]
        return cls(name or p.stem, arts)

    @classmethod
    def from_articles(cls, name: str, articles: Iterable[Article]) -> Corpus:
        return cls(name, list(articles))
