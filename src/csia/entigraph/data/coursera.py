"""Coursera Exam QA from L-Eval (An et al., 2023): 15 lecture transcripts, 124K tokens (§2.5.3).

Source file: github.com/OpenLMLab/LEval, ``LEval-data/Closed-ended-tasks/coursera.jsonl`` (the repo is
GPL-3.0: we only download the data at run time and reuse no code). Each line has the transcript
(``input``), the questions with inline options (``instructions``) and the answers (``outputs``, e.g.
``"BD"``: several correct choices, variable number of options).

L-Eval gives no title/author/year; DECISIONS D-EG-11: the title is the first line of the transcript,
the author is "Coursera" and the year is empty.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from csia.entigraph.data.schema import Article, Corpus, Question

COURSERA_URL = (
    "https://raw.githubusercontent.com/OpenLMLab/LEval/main/LEval-data/Closed-ended-tasks/coursera.jsonl"
)
_OPTION = re.compile(r"^\s*([A-J])\.\s*(.*\S)\s*$")
_QNUM = re.compile(r"^\s*Question\s*\d+\.\s*", re.IGNORECASE)


def download_coursera(cache_dir: str | Path, url: str = COURSERA_URL, timeout_s: float = 120.0) -> Path:
    out = Path(cache_dir) / "coursera.jsonl"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            out.write_bytes(resp.read())
    return out


def parse_instruction(instruction: str) -> tuple[str, tuple[str, ...]]:
    """Split ``"Question 3. ...\\nA. x\\nB. y"`` into (statement, options)."""
    stem: list[str] = []
    options: list[str] = []
    for line in instruction.splitlines():
        m = _OPTION.match(line)
        if m and (options or stem):
            options.append(m.group(2))
        elif options:
            options[-1] += " " + line.strip()
        else:
            stem.append(line)
    statement = _QNUM.sub("", " ".join(s.strip() for s in stem if s.strip()))
    return statement, tuple(options)


def parse_coursera_records(records: list[dict[str, Any]]) -> Corpus:
    articles = []
    for ai, rec in enumerate(records):
        text: str = rec["input"]
        title = text.strip().splitlines()[0].strip() if text.strip() else f"Lecture {ai + 1}"
        questions = []
        for qi, (instr, out) in enumerate(zip(rec["instructions"], rec["outputs"], strict=True)):
            statement, options = parse_instruction(instr)
            answer = "".join(sorted(set(re.sub(r"[^A-J]", "", str(out).upper()))))
            if not options or not answer:
                continue
            questions.append(Question(f"coursera-{ai:02d}-{qi:02d}", statement, options, answer))
        articles.append(
            Article(title=title, author="Coursera", year="", text=text, topic="lecture", questions=questions)
        )
    return Corpus("coursera", articles)


def load_coursera(path: str | Path) -> Corpus:
    with Path(path).open(encoding="utf-8") as fh:
        return parse_coursera_records([json.loads(line) for line in fh if line.strip()])
