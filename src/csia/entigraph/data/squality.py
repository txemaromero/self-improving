"""sQuALITY human summaries for the closed-book summarization evaluation (§2.4.3, Ap. A.7.2).

Source: github.com/nyu-mll/SQuALITY (Wang et al., 2022). The summaries are distributed under CC BY 4.0
(``data/LICENSE``) and the stories under the Project Gutenberg license (``data/GUTENBERG_LICENSE``); the
files are downloaded at run time only and never vendored.

Format (one JSON object per line of ``{train,dev,test}.jsonl``)::

    {"metadata": {"passage_id": <Gutenberg id>, "uid": ..., "license": ...},
     "document": <story text>,
     "questions": [{"question_text": ..., "question_number": 1..5,
                    "responses": [{"worker_id": ..., "uid": ..., "response_text": <summary>}, ...]}, ...]}

The first question of every story is "What is the plot of the story?" and each question has four reference
responses (README). Decisions (the thesis only says "human-written summaries from sQuALITY"):

* **Version**: ``v1-3/txt`` (latest, fixes truncated stories of v1.2), all three splits.
* **Reference**: the plot question's **first** response. Evidence: the "Human summary" printed for
  "Cosmic Yo-Yo" in Ap. A.7.2 is, word for word, response 0 of question 1 of that story (v1.3 train split;
  checked when this module was written). Question and reference index are configurable.
* **Matching** to QuALITY articles is by normalised title: sQuALITY records carry no title, so a story
  matches an article when one of the first ``header_lines`` non-empty lines of its document equals the
  article title (or its first line) after NFKD accent stripping, lower-casing, ``&`` → ``and`` and removal of
  every non-alphanumeric character. Title collisions are resolved by the author's surname appearing in the
  header. On v1.3 against QuALITY v1.0.1 train+dev this matched 75 of the 127 stories, the same 75 whose
  ``passage_id`` equals a QuALITY ``article_id``, with no false match (measured when this module was
  written); only those articles can be evaluated.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from csia.entigraph.data.schema import Article

log = logging.getLogger(__name__)

SQUALITY_RAW_URL = "https://raw.githubusercontent.com/nyu-mll/SQuALITY/main/data/{version}/{split}.jsonl"
DEFAULT_VERSION = "v1-3/txt"
SPLITS = ("train", "dev", "test")
PLOT_QUESTION = "What is the plot of the story?"


@dataclass(frozen=True)
class SQuALITYResponse:
    worker_id: str
    uid: str
    text: str


@dataclass(frozen=True)
class SQuALITYQuestion:
    text: str
    number: int
    responses: tuple[SQuALITYResponse, ...]


@dataclass
class SQuALITYStory:
    passage_id: str
    uid: str
    document: str
    questions: list[SQuALITYQuestion] = field(default_factory=list)
    split: str = ""

    def question(self, text: str = PLOT_QUESTION) -> SQuALITYQuestion | None:
        """The question with this text (case/space-insensitive); for the plot question, falls back to
        ``question_number == 1`` (README: the first question is always the plot question)."""
        want = " ".join(text.lower().split())
        for q in self.questions:
            if " ".join(q.text.lower().split()) == want:
                return q
        if want == " ".join(PLOT_QUESTION.lower().split()):
            return next((q for q in self.questions if q.number == 1), None)
        return None

    def header(self, n_lines: int) -> list[str]:
        return [line.strip() for line in self.document.split("\n") if line.strip()][:n_lines]


def download_squality(
    cache_dir: str | Path,
    version: str = DEFAULT_VERSION,
    splits: Sequence[str] = SPLITS,
    timeout_s: float = 120.0,
) -> Path:
    """Download the JSONL splits into ``cache_dir/<version>/`` (idempotent). Needs network."""
    out = Path(cache_dir) / version.replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    for split in splits:
        target = out / f"{split}.jsonl"
        if target.exists() and target.stat().st_size > 0:
            continue
        url = SQUALITY_RAW_URL.format(version=version, split=split)
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            data = resp.read()
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)
    return out


def parse_squality_records(records: Iterable[Mapping[str, Any]], split: str = "") -> list[SQuALITYStory]:
    stories = []
    for rec in records:
        meta = rec.get("metadata", {}) or {}
        questions = []
        for qd in rec.get("questions", []):
            responses = tuple(
                SQuALITYResponse(str(r.get("worker_id", "")), str(r.get("uid", "")), str(r["response_text"]))
                for r in qd.get("responses", [])
            )
            questions.append(
                SQuALITYQuestion(str(qd["question_text"]), int(qd.get("question_number", 0)), responses)
            )
        stories.append(
            SQuALITYStory(
                passage_id=str(meta.get("passage_id", "")),
                uid=str(meta.get("uid", "")),
                document=str(rec["document"]),
                questions=questions,
                split=split,
            )
        )
    return stories


def load_squality(directory: str | Path, splits: Sequence[str] = SPLITS) -> list[SQuALITYStory]:
    d = Path(directory)
    stories: list[SQuALITYStory] = []
    for split in splits:
        path = d / f"{split}.jsonl"
        with path.open(encoding="utf-8") as fh:
            stories += parse_squality_records((json.loads(line) for line in fh if line.strip()), split=split)
    return stories


def title_key(title: str) -> str:
    """Normalised title: accents stripped, lower case, ``&`` → ``and``, only ``[a-z0-9]`` kept."""
    t = unicodedata.normalize("NFKD", title)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower().replace("&", "and")
    return re.sub(r"[^a-z0-9]+", "", t)


def _title_keys(article: Article) -> set[str]:
    lines = [ln for ln in article.title.splitlines() if ln.strip()]
    keys = {title_key(article.title)}
    if lines:
        keys.add(title_key(lines[0]))
    return {k for k in keys if k}


def _surname(author: str) -> str:
    """``"Rocklynne, Ross"`` → ``"rocklynne"``; ``"Ross Rocklynne"`` → ``"rocklynne"``."""
    a = author.split(",")[0] if "," in author else (author.split() or [""])[-1]
    return title_key(a)


def match_stories_to_articles(
    stories: Sequence[SQuALITYStory], articles: Sequence[Article], header_lines: int = 40
) -> dict[str, SQuALITYStory]:
    """Article uid → matching sQuALITY story (see the module docstring for the rule)."""
    by_key: dict[str, list[Article]] = {}
    for art in articles:
        for k in _title_keys(art):
            by_key.setdefault(k, []).append(art)
    candidates: dict[str, list[SQuALITYStory]] = {}
    for story in stories:
        header = story.header(header_lines)
        header_keys = [title_key(line) for line in header]
        header_blob = title_key(" ".join(header))
        matched: dict[str, Article] = {}
        for k in header_keys:
            for art in by_key.get(k, []):
                matched[art.uid] = art
        if len(matched) > 1:  # title collision: keep the articles whose author's surname is in the header
            by_author = {
                u: a for u, a in matched.items() if _surname(a.author) and _surname(a.author) in header_blob
            }
            matched = by_author if by_author else {}
            if not matched:
                log.warning("sQuALITY story %s matches several articles; skipped", story.passage_id)
        for uid in matched:
            candidates.setdefault(uid, []).append(story)
    out: dict[str, SQuALITYStory] = {}
    for uid, found in candidates.items():
        distinct = {s.uid or s.passage_id: s for s in found}
        if len(distinct) == 1:
            out[uid] = next(iter(distinct.values()))
        else:
            log.warning("article %r matches %d sQuALITY stories; skipped", uid, len(distinct))
    return out


def human_summaries(
    stories: Sequence[SQuALITYStory],
    articles: Sequence[Article],
    *,
    question: str = PLOT_QUESTION,
    reference_index: int = 0,
    header_lines: int = 40,
) -> dict[str, str]:
    """Article uid → the human summary used as normaliser (plot question, first reference by default)."""
    out: dict[str, str] = {}
    for uid, story in match_stories_to_articles(stories, articles, header_lines).items():
        q = story.question(question)
        if q is None or reference_index >= len(q.responses):
            log.warning(
                "sQuALITY story %s has no response %d to %r", story.passage_id, reference_index, question
            )
            continue
        text = q.responses[reference_index].text.strip()
        if text:
            out[uid] = text
    return out
