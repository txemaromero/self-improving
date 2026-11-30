"""QuALITY (Pang et al., 2022): 265 articles, 4,609 four-choice questions (§2.3, Ap. A.1).

Source: github.com/nyu-mll/quality, release v1.0.1 (the HTML-stripped train and dev files, as in the
official EntiGraph code). Articles are deduplicated by ``"<title> by <author>"`` and the questions of
duplicates are merged; questions are sorted by statement and articles by title (official
``tasks/quality.py``). DECISIONS D-EG-10: 265/4,609 should equal train+dev deduplicated — checked by
:func:`check_counts` on the real data.
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from csia.entigraph.data.schema import Article, Corpus, Question

QUALITY_ZIP_URL = "https://github.com/nyu-mll/quality/raw/main/data/v1.0.1/QuALITY.v1.0.1.zip"
SPLIT_FILE = "QuALITY.v1.0.1.htmlstripped.{split}"
EXPECTED_ARTICLES = 265  # §2.3
EXPECTED_QUESTIONS = 4609  # §2.3


def download_quality(cache_dir: str | Path, url: str = QUALITY_ZIP_URL, timeout_s: float = 120.0) -> Path:
    """Download and extract the official zip into ``cache_dir`` (idempotent). Needs network."""
    out = Path(cache_dir)
    marker = out / SPLIT_FILE.format(split="dev")
    if marker.exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name.startswith("QuALITY.v1.0.1.htmlstripped."):
                (out / name).write_bytes(zf.read(member))
    if not marker.exists():
        raise FileNotFoundError(f"{marker.name} not found in {url}")
    return out


def _read_split(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def parse_quality_records(records: Iterable[dict[str, Any]]) -> list[Article]:
    """Official record format: article/title/author/year/topic + questions with gold_label (1-based)."""
    by_uid: dict[str, Article] = {}
    for rec in records:
        questions = []
        for qd in rec["questions"]:
            gold = int(qd["gold_label"])
            questions.append(
                {
                    "statement": qd["question"],
                    "options": tuple(qd["options"]),
                    "answer": chr(gold - 1 + 65),
                    "difficult": bool(qd.get("difficult", False)),
                }
            )
        art = Article(
            title=rec["title"],
            author=rec["author"],
            year=str(rec.get("year", "")),
            text=rec["article"],
            topic=rec.get("topic", "") or "",
        )
        key = art.uid
        if key not in by_uid:
            by_uid[key] = art
        by_uid[key].questions.extend(
            Question("", q["statement"], q["options"], q["answer"], q["difficult"]) for q in questions
        )
    articles = sorted(by_uid.values(), key=lambda a: a.title)
    for ai, art in enumerate(articles):
        ordered = sorted(art.questions, key=lambda q: q.statement)
        art.questions = [
            Question(f"quality-{ai:03d}-{qi:02d}", q.statement, q.options, q.answer, q.difficult)
            for qi, q in enumerate(ordered)
        ]
    return articles


def load_quality(directory: str | Path, splits: Sequence[str] = ("train", "dev")) -> Corpus:
    d = Path(directory)
    records: list[dict[str, Any]] = []
    for split in splits:
        records += _read_split(d / SPLIT_FILE.format(split=split))
    return Corpus("quality", parse_quality_records(records))


def check_counts(corpus: Corpus) -> list[str]:
    """Return discrepancies with the thesis counts (empty if 265 articles / 4,609 questions)."""
    problems = []
    if len(corpus) != EXPECTED_ARTICLES:
        problems.append(f"{len(corpus)} articles, thesis reports {EXPECTED_ARTICLES} (§2.3)")
    if corpus.n_questions() != EXPECTED_QUESTIONS:
        problems.append(f"{corpus.n_questions()} questions, thesis reports {EXPECTED_QUESTIONS} (§2.3)")
    return problems
