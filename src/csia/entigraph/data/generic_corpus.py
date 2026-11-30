"""Apply EntiGraph to your own corpus.

Accepted inputs:
* a directory of ``.txt`` / ``.md`` files (title = file stem unless the first line is a Markdown ``#``
  heading; author/year from the defaults);
* a ``.jsonl`` file with ``title``, ``author``, ``year``, ``text`` per line (optional ``questions`` in the
  csia format: ``statement``, ``options``, ``answer``).
"""

from __future__ import annotations

import json
from pathlib import Path

from csia.entigraph.data.schema import Article, Corpus, Question


def load_generic_corpus(path: str | Path, *, default_author: str = "", default_year: str = "") -> Corpus:
    p = Path(path)
    articles: list[Article] = []
    if p.is_dir():
        for f in sorted([*p.glob("*.txt"), *p.glob("*.md")]):
            text = f.read_text(encoding="utf-8")
            title = f.stem
            first = text.lstrip().splitlines()[0] if text.strip() else ""
            if f.suffix == ".md" and first.startswith("#"):
                title = first.lstrip("#").strip()
                text = text.lstrip()[len(first) :].lstrip("\n")
            articles.append(Article(title=title, author=default_author, year=default_year, text=text))
    elif p.suffix == ".jsonl":
        with p.open(encoding="utf-8") as fh:
            for li, line in enumerate(fh):
                if not line.strip():
                    continue
                d = json.loads(line)
                if "text" not in d or "title" not in d:
                    raise ValueError(f"{p}:{li + 1}: each record needs 'title' and 'text'")
                qs = [
                    Question(
                        q.get("uid", f"{p.stem}-{li}-{qi}"),
                        q["statement"],
                        tuple(q["options"]),
                        q["answer"],
                        bool(q.get("difficult", False)),
                    )
                    for qi, q in enumerate(d.get("questions", []))
                ]
                articles.append(
                    Article(
                        title=d["title"],
                        author=d.get("author", default_author),
                        year=str(d.get("year", default_year)),
                        text=d["text"],
                        topic=d.get("topic", ""),
                        questions=qs,
                    )
                )
    else:
        raise ValueError(f"unsupported corpus path {p}: give a directory of .txt/.md files or a .jsonl file")
    if not articles:
        raise ValueError(f"no documents found in {p}")
    return Corpus(p.stem, articles)
