"""Answer parsers shared across benchmarks.

Each parser returns ``None`` when the output cannot be parsed, so callers can report a parse-error rate
(e.g. QuALITY discards samples that do not end with a valid choice, §2.4.2 / Ap. A.7.1).
"""

from __future__ import annotations

import re

_YES_NO = re.compile(r"\b(yes|no)\b[\s\.\!\*\"']*\Z", re.IGNORECASE)
_INT = re.compile(r"-?\d+")
_LETTER_LIST = re.compile(r"\b([A-Z])\b")


def parse_final_choice(text: str, choices: str = "ABCD") -> str | None:
    """QuALITY rule (Ap. A.7.1): valid iff the last two characters are ``<letter>.``.

    Trailing whitespace is ignored; anything else after the letter makes the sample invalid.
    """
    t = text.rstrip()
    if len(t) >= 2 and t[-1] == "." and t[-2] in choices:
        return t[-2]
    return None


def parse_multi_choice(
    text: str, valid: str = "ABCDEFGHIJ", marker: str = "Answer:"
) -> frozenset[str] | None:
    """Several correct letters (Coursera Exam QA, §2.5.3): the letters after the last ``Answer:``.

    Returns ``None`` if there is no marker or no valid letter after it.
    """
    pos = text.rfind(marker)
    if pos == -1:
        return None
    tail = text[pos + len(marker) :]
    letters = {m for m in _LETTER_LIST.findall(tail) if m in valid}
    return frozenset(letters) if letters else None


def parse_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` (balanced braces)."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    i = start + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
        out.append(c)
        i += 1
    return None


def parse_aime_integer(text: str) -> int | None:
    """AIME answers are integers 000-999 (§4.4.2). Prefer ``\\boxed{}``, else the last integer."""
    boxed = parse_boxed(text)
    candidates = _INT.findall(boxed) if boxed is not None else _INT.findall(text)
    if not candidates:
        return None
    value = int(candidates[-1])
    return value if 0 <= value <= 999 else None


def parse_yes_no(text: str) -> bool | None:
    """Final ``Yes``/``No`` on its own line (grading prompt, Ap. B.4.4)."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    m = _YES_NO.search(lines[-1])
    if m is None:
        return None
    return m.group(1).lower() == "yes"
