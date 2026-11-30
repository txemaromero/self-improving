r"""Answer extraction and equivalence for AIME24, MATH500 and GPQA Diamond (§4.4.2, App. B.4.5).

Rule-based scoring follows the official lm-evaluation-harness tasks of github.com/simplescaling/s1
(``eval/lm-evaluation-harness/lm_eval/tasks/{aime,openai_math,gpqa/openai}/utils.py``, commit 77272c6;
fork of EleutherAI's harness, Copyright (c) 2020 EleutherAI, MIT License):

1. keep the text after the ``<|im_start|>answer`` delimiter (``split_tokens``);
2. take the last ``\boxed{}`` (``last_boxed_only_string``/``remove_boxed``), else the text after
   ``Answer:`` (``ANSWER_PATTERN``, adapted by the authors from openai/simple-evals, MIT License);
3. AIME compares integers (``"023"`` == ``"23"``); GPQA compares letters.

The official harness then hands every non-trivial case to an LLM "processor" (``PROCESSOR=gpt-4o-mini``)
that matches the attempt against the gold answer. :class:`LLMAnswerExtractor` reproduces that step with
the official prompts (ported verbatim, MIT) through :class:`csia.core.llm.LLMClient`. Without an LLM,
MATH500 answers are compared after a LaTeX normalisation adapted from Hendrycks et al.'s MATH
``strip_string`` (github.com/hendrycks/math, MIT License, as vendored in the harness'
``hendrycks_math/utils.py``) and the Minerva ``normalize_final_answer`` (Lewkowycz et al. 2022, App. D,
as in the harness' ``minerva_math/utils.py``), plus a sympy-free numeric comparison. Re-implemented.

Deviations from the official rules (all on the side of extracting more answers without an LLM): the
*last* ``Answer:`` is used (the official greedy DOTALL regex returns the text after the *first* one),
AIME falls back to the last integer, and GPQA also accepts a final standalone letter or "the answer is
(X)". The official GPQA scorer replaces an unextractable answer by ``"A"``; here that is opt-in
(``gpqa_fallback_letter``).
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from csia.core.llm import LLMClient, LLMRequest, MockResponder, regex_responder
from csia.s1.data.schema import EvalItem

log = logging.getLogger(__name__)

AIME = "aime24"
MATH = "math500"
GPQA = "gpqa_diamond"

_BENCH_ALIASES = {
    "aime": AIME,
    "aime24": AIME,
    "aime24_nofigures": AIME,
    "aime24_figures": AIME,
    "aime25": AIME,
    "math": MATH,
    "math500": MATH,
    "openai_math": MATH,
    "gpqa": GPQA,
    "gpqa_diamond": GPQA,
    "gpqa_diamond_openai": GPQA,
}


def benchmark_kind(name: str) -> str:
    """``"aime24"``, ``"math500"`` or ``"gpqa_diamond"`` (scoring rule) for a benchmark name."""
    key = name.strip().lower()
    if key not in _BENCH_ALIASES:
        raise KeyError(f"unknown benchmark {name!r}; expected one of {sorted(set(_BENCH_ALIASES.values()))}")
    return _BENCH_ALIASES[key]


# ----------------------------------------------------------------------------------- answer section
#: Official ``split_tokens`` (end-of-thinking delimiter of s1, App. B.4.5).
ANSWER_DELIMITERS = ("<|im_start|>answer\n", "<|im_start|>")


def split_answer_section(text: str) -> str:
    """Text after the answer delimiter, as the official ``process_results`` (whole text if absent)."""
    if ANSWER_DELIMITERS[0] in text:
        return text.split(ANSWER_DELIMITERS[0])[-1]
    if ANSWER_DELIMITERS[1] in text:
        tail = text.split(ANSWER_DELIMITERS[1])[-1]
        return "\n".join(tail.split("\n")[1:]) if "\n" in tail else tail
    return text


# ------------------------------------------------------------------------------------------ boxed
_BOX_START = re.compile(r"\\(?:boxed|fbox)\b")


def last_boxed(text: str) -> str | None:
    r"""Content of the last ``\boxed{...}`` / ``\fbox{...}`` (balanced braces) or ``\boxed x``.

    Same idea as the official ``last_boxed_only_string`` + ``remove_boxed``, but the *last* box wins
    regardless of its form (the official code prefers any ``\boxed `` with a space).
    """
    for m in reversed(list(_BOX_START.finditer(text))):
        i = m.end()
        while i < len(text) and text[i] == " ":
            i += 1
        if i < len(text) and text[i] == "{":
            depth, j = 0, i
            while j < len(text):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[i + 1 : j]
                j += 1
            continue  # unbalanced: try an earlier box
        if i > m.end():  # "\boxed 5$" form: up to the next "$" (official)
            return text[i:].split("$")[0].strip()
    return None


# --------------------------------------------------------------------------------- Answer: marker
#: Official ``ANSWER_PATTERN`` = r"(?i)Answer\s*:\s*(.*)"; we locate every occurrence and keep the last.
_ANSWER_MARKER = re.compile(r"(?i)answer\s*:\s*")
_THE_ANSWER_IS = re.compile(r"(?i)\b(?:the\s+)?(?:final\s+)?answer\s+is\s*:?\s*")


def answer_tail(text: str) -> str | None:
    """Text after the last ``Answer:`` marker (``None`` if there is none)."""
    matches = list(_ANSWER_MARKER.finditer(text))
    return text[matches[-1].end() :] if matches else None


def _first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _clean_answer_line(s: str) -> str:
    s = s.strip()
    s = re.sub(r"(?i)^(?:the\s+)?(?:final\s+)?answer\s+is\s*:?\s*", "", s)
    s = re.sub(r"(?i)\s*I hope it is correct\.?\s*$", "", s)
    s = s.strip().strip("*").strip().rstrip(".").strip()
    if len(s) >= 2 and s.startswith("$") and s.endswith("$"):
        s = s.strip("$").strip()
    for left, right in (("\\(", "\\)"), ("\\[", "\\]")):
        if s.startswith(left) and s.endswith(right):
            s = s[len(left) : -len(right)].strip()
    return s.rstrip(".").strip()


def _pre_extract(text: str) -> tuple[str | None, str]:
    """Official pre-extraction: (boxed content or ``Answer:`` tail or ``None``, answer section)."""
    section = split_answer_section(text)
    boxed = last_boxed(section)
    if boxed is not None:
        return boxed.strip(), section
    tail = answer_tail(section)
    if tail is not None:
        return tail.strip(), section
    return None, section


# ------------------------------------------------------------------------------------------- AIME
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _strip_thousands(s: str) -> str:
    s = s.replace("{,}", ",").replace(",\\!", ",").replace("\\!", "")
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)


def _aime_int(candidate: str, *, prefer_leading: bool) -> int | None:
    s = _strip_thousands(_unwrap_text_commands(candidate)).replace("$", "").strip()
    s = s.strip("*").strip()
    numbers = _NUMBER.findall(s)
    if not numbers:
        return None
    leading = _NUMBER.match(s)
    token = leading.group(0) if (prefer_leading and leading) else numbers[-1]
    value = Fraction(token)
    if value.denominator != 1:
        return None
    return int(value)


def extract_aime(text: str) -> str | None:
    r"""AIME answer: ``\boxed{}`` first, then ``Answer:``, then the last integer; ``None`` outside 0–999."""
    candidate, section = _pre_extract(text)
    value: int | None = None
    if candidate is not None:
        boxed = last_boxed(section) is not None
        line = candidate if boxed else _clean_answer_line(_first_line(candidate))
        value = _aime_int(line, prefer_leading=True)
        if value is None and not boxed:
            value = _aime_int(candidate, prefer_leading=False)
    if value is None:
        value = _aime_int(section, prefer_leading=False)
    if value is None or not 0 <= value <= 999:  # "All AIME answers are integers ranging from 000 to 999"
        return None
    return str(value)


# ------------------------------------------------------------------------------------------- GPQA
_LETTER_LEADING = re.compile(r"^[\s(\[{*'\"]*([A-D])(?![A-Za-z])")
_LETTER_ONLY = re.compile(r"^\W*([A-Da-d])\W*$")
_LETTER_PHRASE = re.compile(
    r"(?:[Aa]nswer|[Oo]ption|[Cc]hoice)\s*(?:is\s*)?:?\s*(?:\*\*)?[(\[]?([A-D])(?![A-Za-z])"
)


def _letter(candidate: str) -> str | None:
    s = _unwrap_text_commands(candidate).replace("$", "").strip()
    m = _LETTER_ONLY.match(s)
    if m:
        return m.group(1).upper()
    m = _LETTER_LEADING.match(s)
    return m.group(1) if m else None


def extract_gpqa(text: str) -> str | None:
    r"""GPQA letter from ``\boxed{X}``, ``Answer: X``, a final standalone letter or "the answer is (X)"."""
    candidate, section = _pre_extract(text)
    if candidate is not None:
        boxed = last_boxed(section) is not None
        letter = _letter(candidate if boxed else _first_line(candidate))
        if letter is not None:
            return letter
    last = _first_line("\n".join(reversed(section.splitlines())))
    m = _LETTER_ONLY.match(_unwrap_text_commands(last).replace("$", ""))
    if m and m.group(1).isupper():
        return m.group(1)
    phrases = _LETTER_PHRASE.findall(section)
    return phrases[-1] if phrases else None


# ------------------------------------------------------------------------------------------- MATH
_TEXT_COMMANDS = ("text", "textbf", "textit", "textrm", "mathrm", "mathbf", "mbox", "operatorname")

#: Units removed from MATH answers (Minerva REMOVED_EXPRESSIONS + common units in MATH answers).
_UNITS = (
    "square units", "square feet", "square inches", "square meters", "square centimeters", "sq units",
    "units", "unit", "degrees", "degree", "cm", "mm", "km", "m", "meters", "meter", "inches", "inch",
    "feet", "foot", "ft", "yards", "miles", "mph", "hours", "hour", "minutes", "minute", "seconds",
    "second", "days", "weeks", "years", "dollars", "dollar", "cents", "cent", "pounds", "ounces", "gm",
    "grams", "kg", "liters", "points", "ways", "integers", "digits", "students", "edges", "meals",
    "multiples", "sue", "people", "children", "tickets", "cups", "boxes", "pages", "games", "%",
)  # fmt: skip
_UNIT_RE = "|".join(sorted((re.escape(u) for u in _UNITS), key=len, reverse=True))


def _unwrap_text_commands(s: str) -> str:
    r"""``\text{X}`` -> ``X`` for the text-like commands (innermost first, balanced braces)."""
    pattern = re.compile(r"\\(?:" + "|".join(_TEXT_COMMANDS) + r")\s*\{([^{}]*)\}")
    prev = None
    while prev != s:
        prev = s
        s = pattern.sub(lambda m: m.group(1), s)
    return s


def _strip_delimiters(s: str) -> str:
    s = s.strip()
    changed = True
    while changed:
        changed = False
        for left, right in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
            if len(s) >= len(left) + len(right) and s.startswith(left) and s.endswith(right):
                s = s[len(left) : -len(right)].strip()
                changed = True
    return s


def _fix_fracs(s: str) -> str:
    r"""``\frac12`` -> ``\frac{1}{2}``, ``\frac1b`` -> ``\frac{1}{b}`` (Hendrycks ``fix_fracs``)."""
    parts = s.split("\\frac")
    out = parts[0]
    for sub in parts[1:]:
        out += "\\frac"
        if not sub or sub[0] == "{":
            out += sub
            continue
        if len(sub) < 2:
            return s
        a, b = sub[0], sub[1]
        if b != "{":
            out += "{" + a + "}{" + b + "}" + sub[2:]
        else:
            out += "{" + a + "}" + b + sub[2:]
    return out


def _fix_sqrt(s: str) -> str:
    r"""``\sqrt3`` -> ``\sqrt{3}`` (Hendrycks ``fix_sqrt``)."""
    return re.sub(r"\\sqrt(?![{\[a-zA-Z])(.)", r"\\sqrt{\1}", s)


def _fix_a_slash_b(s: str) -> str:
    """``3/4`` -> ``\\frac{3}{4}`` for integers (Hendrycks ``fix_a_slash_b``)."""
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    return f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}" if m else s


def normalize_math_answer(answer: str) -> str:
    """Canonical string of a MATH final answer (adapted from Hendrycks ``strip_string`` + Minerva)."""
    s = answer.strip().replace("\n", " ")
    boxed = last_boxed(s)
    if boxed is not None:
        s = boxed
    s = _strip_delimiters(s)
    s = s.replace("\\!", "").replace("\\\\", "\\")
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\left(?![a-zA-Z])", "", s)
    s = re.sub(r"\\right(?![a-zA-Z])", "", s)
    s = s.replace("\\displaystyle", "")
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ|\\circ|°", "", s)  # degrees
    s = re.sub(r"\^\s*\{\s*\\mathrm\{th\}\s*\}|\\mathrm\{th\}|\^\{th\}", "", s)  # ordinals
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("\\mbox", "\\text")
    # units: "5\text{ cm}" (Hendrycks remove_right_units), "\text{cm}", "\mathrm{cm}", trailing " cm"
    s = re.sub(r"(?<=\S)\s*\\text\{\s+[^{}]*\}\s*$", "", s)
    s = re.sub(r"\\(?:text|mathrm)\{\s*(?:" + _UNIT_RE + r")(?:\^\{?[23]\}?)?\s*\}", "", s)
    s = _unwrap_text_commands(s)
    s = re.sub(r"(?<=[\d}])\s+(?:" + _UNIT_RE + r")(?:\^\{?[23]\}?)?\.?$", "", s)
    s = re.sub(r"\\[,;:> ]", "", s).replace("~", "")
    s = s.replace(" ", "")
    s = s.replace("{,}", "")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):  # 100,000 -> 100000
        s = s.replace(",", "")
    s = s.rstrip(".")
    if s.count("=") == 1 and len(s.split("=")[0]) <= 2:  # "x=5" -> "5" (Hendrycks)
        s = s.split("=")[1]
    s = _fix_sqrt(s)
    s = _fix_fracs(s)
    s = _fix_a_slash_b(s)
    s = s.replace("{.", "{0.")
    s = re.sub(r"(?<![\d.])\.(?=\d)", "0.", s)  # ".5" -> "0.5"
    return s


_NUM_RE = re.compile(r"-?(?:\d+(?:\.\d*)?|\.\d+)")
_FRAC_RE = re.compile(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}")


def to_number(s: str) -> Fraction | None:
    r"""Exact value of a normalised answer that is a plain number or ``\frac{a}{b}`` (else ``None``)."""
    if _NUM_RE.fullmatch(s):
        return Fraction(s)
    m = _FRAC_RE.fullmatch(s)
    if m:
        den = Fraction(m.group(3))
        if den == 0:
            return None
        value = Fraction(m.group(2)) / den
        return -value if m.group(1) else value
    return None


def _split_top_level(s: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _scalar_equal(a: str, b: str, numeric: bool) -> bool:
    if a == b:
        return True
    if re.fullmatch(r"\(?[A-Za-z]+\)?", a) and a.lower() == b.lower():  # \text{Navin} vs navin
        return True
    if numeric:
        x, y = to_number(a), to_number(b)
        if x is not None and y is not None:
            return x == y or math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-12)
    return False


def math_equal(prediction: str, gold: str, *, numeric: bool = True) -> bool:
    """Equivalence of two MATH answers after :func:`normalize_math_answer` (no sympy)."""
    a, b = normalize_math_answer(prediction), normalize_math_answer(gold)
    if not a or not b:
        return False
    if _scalar_equal(a, b, numeric):
        return True
    # tuples / intervals: same brackets, compare element-wise in order
    if len(a) >= 2 and len(b) >= 2 and a[0] + a[-1] == b[0] + b[-1] and a[0] in "([" and a[-1] in ")]":
        xs, ys = _split_top_level(a[1:-1]), _split_top_level(b[1:-1])
        if len(xs) == len(ys) > 1:
            return all(_scalar_equal(x, y, numeric) for x, y in zip(xs, ys, strict=True))
    # unbracketed lists ("1,-2" vs "-2,1"): order-insensitive, as the official processor examples
    xs, ys = _split_top_level(a), _split_top_level(b)
    if len(xs) == len(ys) > 1:
        remaining = list(ys)
        for x in xs:
            hit = next((y for y in remaining if _scalar_equal(x, y, numeric)), None)
            if hit is None:
                return False
            remaining.remove(hit)
        return True
    return False


def extract_math(text: str) -> str | None:
    r"""MATH answer: last ``\boxed{}``, else the line after ``Answer:``, else "the answer is …"."""
    candidate, section = _pre_extract(text)
    if candidate is not None:
        boxed = last_boxed(section) is not None
        out = candidate.strip() if boxed else _clean_answer_line(_first_line(candidate))
        return out or None
    matches = list(_THE_ANSWER_IS.finditer(section))
    if matches:
        out = _clean_answer_line(_first_line(section[matches[-1].end() :]))
        return out or None
    return None


# ------------------------------------------------------------------------------------------ public
def extract_answer(benchmark: str, text: str) -> str | None:
    """Rule-based answer of ``text`` for ``benchmark`` (``None`` when nothing can be extracted)."""
    kind = benchmark_kind(benchmark)
    if kind == AIME:
        return extract_aime(text)
    if kind == GPQA:
        return extract_gpqa(text)
    return extract_math(text)


def is_correct(
    benchmark: str,
    prediction_text: str,
    gold: str,
    *,
    numeric: bool = True,
    gpqa_fallback_letter: str | None = None,
) -> bool:
    """Whether ``prediction_text`` (a full model output, or a bare ``"Answer: <x>"``) matches ``gold``.

    ``gpqa_fallback_letter="A"`` reproduces the official GPQA scorer, which counts an unextractable
    answer as ``A`` (gpqa/openai/utils.py); by default such answers are wrong.
    """
    kind = benchmark_kind(benchmark)
    pred = extract_answer(kind, prediction_text)
    if kind == GPQA:
        if pred is None:
            pred = gpqa_fallback_letter
        return pred is not None and pred == str(gold).strip().upper()
    if pred is None:
        return False
    if kind == AIME:
        g = str(gold).strip()
        return g.lstrip("-").isdigit() and int(pred) == int(g)
    return math_equal(pred, str(gold), numeric=numeric)


# ------------------------------------------------------------------------------- LLM "processor"
#: Version of the extraction prompts below (official prompts, simplescaling/s1@77272c6).
EXTRACTOR_PROMPT_VERSION = "s1-lm-eval-processor/77272c6"

#: ``EXTRACTION_TEMPLATE_IDX`` of ``lm_eval/tasks/aime/utils.py`` (official, verbatim; MIT).
AIME_EXTRACTION_TEMPLATE = r"""
Look at the following attempt by a student and extract the student's answer. If it is equivalent (ignoring trivial simplifications) to any of the provided options, return the index of that option starting from 1. Else, return -1.

Examples:

    Options: ['2x+4', '2x', '4x']
    Attempt: The answer is 3+2x.

-1
(the student's answer is not among the options)

    Options: ['72,000']
    Attempt: 72000 \text{ cents}.

1
(always give benefit of the doubt to units and ignore formatting which makes the 1st option match)

    Options: ['2/(-3)', '2/3']
    Attempt: -1 * 2/3

1
(the 1st option matches after trivial simplifications which are fine)

    Options: ['x=5']
    Attempt: 5

1

    Options: ['\dfrac{33}{100}']
    Attempt: 0.33

1

    Options: ['75^\circ']
    Attempt: ...various calculations and explanations...hence the answer is $\boxed{x in 75}$.

1

    Options: ['(1,-3)', '(1,-1)', '(1,0)', '(1,-2)']
    Attempt: -2, 1

4
(ignore whitespace and other formatting which makes the 4th option match)

    Options: ['-2,1']
    Attempt: 1, -2

1
(likely a problem where multiple solutions are possible thus ignore order)

    Options: ['11', '100', '50', '-5', '12', '10']
    Attempt: ...$\boxed{12^{\mathrm{th}}}$.

5

    Options: ['2516_8']
    Attempt: 2516

1
(give benefit of the doubt for different bases)

    Options: ['11\sqrt2']
    Attempt: 11\sqrt{2}

1

    Options: ['11,\! 111,\! 111,\! 100']
    Attempt: 11111111100

1

    Options: ['\text{Navin}']
    Attempt: ...it is navin.

1

---

YOUR TASK


Respond with only the index of the matching option starting from 1 or -1 if there is absolutely no reasonable match. Do not include a rationale.

    Options: %(expression1)s
    Attempt: %(expression2)s
""".strip()

#: ``EXTRACTION_TEMPLATE_IDX`` of ``lm_eval/tasks/openai_math/utils.py`` (official, verbatim; MIT).
MATH_EXTRACTION_TEMPLATE = AIME_EXTRACTION_TEMPLATE.replace(
    "    Options: ['11', '100', '50', '-5', '12', '10']\n    Attempt: ...$\\boxed{12^{\\mathrm{th}}}$.\n\n5",
    "    Options: ['12']\n    Attempt: ...$\\boxed{12^{\\mathrm{th}}}$.\n\n1",
)

#: ``EXTRACTION_TEMPLATE`` of ``lm_eval/tasks/gpqa/openai/utils.py`` (official, verbatim; MIT).
GPQA_EXTRACTION_TEMPLATE = r"""
Look at the following question and an attempt by a student and extract which choice among A, B, C, D the student picked. If the student did not pick any choice, respond with "-1".

Examples:

    Question: ...
    Attempt: Answer: **A**

A

    Question: A) Dinosaur B) Elephant C) Cat D) Dog
    Attempt: ...The answer is therefore Elephant...

B

    Question: ...
    Attempt: Answer: None of the above

-1

    Question: ...
    Attempt: ...Answer: D), because...

D

    Question: ...
(A) 7
(B) 8
(C) 4
(D) 10
    Attempt: 4

C

    Question: ...
    Attempt: ...\\boxed{C}...

C

---

YOUR TASK


Respond only with the capitalized alphabetic letter (without quotes) or -1. Do not include a rationale.

    Question: %(expression1)s
    Attempt: %(expression2)s
""".strip().replace("(A) 7\n(B) 8\n(C) 4\n", "(A) 7 \n(B) 8 \n(C) 4 \n")  # official trailing spaces

#: Official processor sampling: ``ChatCompletionSampler(model="gpt-4o-mini")`` defaults.
PROCESSOR_MODEL = "gpt-4o-mini"
PROCESSOR_TEMPERATURE = 0.5
PROCESSOR_MAX_TOKENS = 1024


def options_string(options: Sequence[str]) -> str:
    """Official rendering: ``"[" + ", ".join("'" + o + "'") + "]"`` (keeps ``\\text`` unescaped)."""
    return "[" + ", ".join("'" + str(o) + "'" for o in options) + "]"


@dataclass(frozen=True)
class GradeResult:
    correct: bool
    answer: str | None  # extracted answer (the gold string when the processor matched it)
    method: Literal["rule", "llm", "fallback"]
    response: str | None = None  # raw processor response
    error: str | None = None


class LLMAnswerExtractor:
    """Official-style answer processor on top of :class:`LLMClient`, with rule-based fallback.

    Flow per output (mirrors ``process_results`` of the official tasks):

    * rules first (``rule_first=True``): if the rule-based scorer already says *correct* (AIME/MATH)
      or extracts a letter (GPQA), no LLM call is made. With ``rule_first=False`` only the official
      shortcuts skip the LLM (both answers digits for AIME/MATH; an exact letter for GPQA);
    * otherwise the processor gets the official prompt: for AIME/MATH the gold answer as the only
      option (``"1"`` = equivalent, ``"-1"`` = not), for GPQA the question with its choices;
    * an unparseable response or an LLM error falls back to the rule-based result.

    The prompts are configurable; their provenance is :data:`EXTRACTOR_PROMPT_VERSION`. Pass
    ``model=None`` to use the client's configured model (the official one is ``gpt-4o-mini``).
    """

    def __init__(
        self,
        client: LLMClient,
        *,
        model: str | None = None,
        aime_template: str = AIME_EXTRACTION_TEMPLATE,
        math_template: str = MATH_EXTRACTION_TEMPLATE,
        gpqa_template: str = GPQA_EXTRACTION_TEMPLATE,
        temperature: float | None = PROCESSOR_TEMPERATURE,
        max_tokens: int = PROCESSOR_MAX_TOKENS,
        rule_first: bool = True,
        gpqa_fallback_letter: str | None = None,
        prompt_version: str = EXTRACTOR_PROMPT_VERSION,
        tag: str = "s1/answer_extraction",
    ) -> None:
        self.client = client
        self.model = model
        self.templates = {AIME: aime_template, MATH: math_template, GPQA: gpqa_template}
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.rule_first = rule_first
        self.gpqa_fallback_letter = gpqa_fallback_letter
        self.prompt_version = prompt_version
        self.tag = tag
        self.counts: Counter[str] = Counter()  # GradeResult.method, plus "error" for failed processor calls

    # -------------------------------------------------------------------------------- planning
    def _rule(self, kind: str, text: str, gold: str) -> GradeResult:
        correct = is_correct(kind, text, gold, gpqa_fallback_letter=self.gpqa_fallback_letter)
        answer = extract_answer(kind, text)
        if kind == GPQA and answer is None:
            answer = self.gpqa_fallback_letter
        return GradeResult(correct, answer, "rule")

    def _shortcut(self, kind: str, text: str, gold: str) -> GradeResult | None:
        """Decision without the LLM, or ``None`` if the processor must be asked."""
        if self.rule_first:
            if kind == GPQA:
                letter = extract_gpqa(text)
                if letter is not None:
                    return GradeResult(letter == gold.strip().upper(), letter, "rule")
            elif is_correct(kind, text, gold):
                return self._rule(kind, text, gold)
        pre, _ = _pre_extract(text)
        if kind == GPQA:
            a = (pre or "").strip()
            a = a.upper() if a in ("a", "b", "c", "d") else a
            if a in ("A", "B", "C", "D"):
                return GradeResult(a == gold.strip().upper(), a, "rule")
            return None
        g = normalize_answer_gold(kind, gold)
        if pre is not None and pre.isdigit() and g.isdigit():  # official: compare str(int(.))
            a = str(int(pre))
            return GradeResult(a == g, a, "rule")
        return None

    def build_request(
        self, benchmark: str, text: str, gold: str, *, question: str | None = None
    ) -> LLMRequest | None:
        """The processor request for one output, or ``None`` when the rules decide alone."""
        kind = benchmark_kind(benchmark)
        if self._shortcut(kind, text, gold) is not None:
            return None
        pre, section = _pre_extract(text)
        attempt = pre if pre is not None else section
        if kind == GPQA:
            prompt = self.templates[GPQA] % {"expression1": question or "...", "expression2": attempt}
        else:
            options = options_string([normalize_answer_gold(kind, gold)])
            prompt = self.templates[kind] % {"expression1": options, "expression2": attempt}
        return LLMRequest.from_prompt(
            prompt, model=self.model, temperature=self.temperature, max_tokens=self.max_tokens, tag=self.tag
        )

    def _interpret(self, kind: str, text: str, gold: str, response: str) -> GradeResult:
        r = response.strip()
        if kind == GPQA:
            if r in ("A", "B", "C", "D"):
                return GradeResult(r == gold.strip().upper(), r, "llm", response)
            if r == "-1":
                letter = self.gpqa_fallback_letter
                return GradeResult(
                    letter is not None and letter == gold.strip().upper(), letter, "llm", response
                )
        elif re.fullmatch(r"-?\d+", r):
            idx = int(r)
            if idx == 1:
                return GradeResult(True, normalize_answer_gold(kind, gold), "llm", response)
            if idx == -1:
                return GradeResult(False, extract_answer(kind, text), "llm", response)
        fb = self._rule(kind, text, gold)
        return GradeResult(
            fb.correct, fb.answer, "fallback", response, f"unparseable processor response: {r[:80]!r}"
        )

    # -------------------------------------------------------------------------------- running
    async def agrade(
        self, benchmark: str, text: str, gold: str, *, question: str | None = None
    ) -> GradeResult:
        res = await self._agrade(benchmark, text, gold, question=question)
        self.counts[res.method] += 1
        if res.error is not None:
            self.counts["error"] += 1
        return res

    async def _agrade(
        self, benchmark: str, text: str, gold: str, *, question: str | None = None
    ) -> GradeResult:
        kind = benchmark_kind(benchmark)
        shortcut = self._shortcut(kind, text, gold)
        if shortcut is not None:
            return shortcut
        request = self.build_request(kind, text, gold, question=question)
        assert request is not None
        try:
            completion = await self.client.complete(request)
        except Exception as exc:  # budget, transport, forbidden backend: never lose the sample
            log.warning("answer processor failed (%s); using rule-based extraction", exc)
            fb = self._rule(kind, text, gold)
            return GradeResult(fb.correct, fb.answer, "fallback", None, str(exc))
        return self._interpret(kind, text, gold, completion.text)

    async def agrade_many(self, records: Sequence[tuple[str, str, str, str | None]]) -> list[GradeResult]:
        """Grade ``(benchmark, text, gold, question)`` tuples concurrently (order preserved)."""
        return list(await asyncio.gather(*(self.agrade(b, t, g, question=q) for b, t, g, q in records)))

    def grade(self, benchmark: str, text: str, gold: str, *, question: str | None = None) -> GradeResult:
        return asyncio.run(self.agrade(benchmark, text, gold, question=question))

    def grade_many(self, records: Sequence[tuple[str, str, str, str | None]]) -> list[GradeResult]:
        return asyncio.run(self.agrade_many(records))

    def score(self, item: EvalItem, text: str) -> bool:
        """The ``Scorer`` interface of :mod:`csia.s1.eval.run`: the processor's verdict (D-S1-15).

        GPQA gets the question with its choices, as the official processor prompt needs.
        """
        return self.grade(item.benchmark, text, item.answer, question=item.question).correct

    def extract(self, benchmark: str, text: str, gold: str, *, question: str | None = None) -> str | None:
        """Extracted answer (the official processor needs the gold answer to resolve options)."""
        return self.grade(benchmark, text, gold, question=question).answer


def normalize_answer_gold(benchmark: str, gold: str) -> str:
    """Official ``gt``: ``str(int(answer))`` when the answer is all digits, else the answer itself."""
    g = str(gold).strip()
    return str(int(g)) if g.isdigit() else g


# ------------------------------------------------------------------------------------ mock support
def _mock_option_index(req: LLMRequest, _rng: object) -> str:
    """Simulated processor for AIME/MATH prompts: rule-based equivalence against the options."""
    text = req.last_user_text
    m = re.search(r"YOUR TASK.*?Options: \[(.*)\]\n\s*Attempt: (.*)\Z", text, re.DOTALL)
    if m is None:
        return "-1"
    options = [o.strip().strip("'") for o in _split_top_level(m.group(1))]
    attempt = m.group(2).strip()
    for i, option in enumerate(options, start=1):
        if math_equal(attempt, option) or normalize_math_answer(attempt) == normalize_math_answer(option):
            return str(i)
    return "-1"


def _mock_choice_letter(req: LLMRequest, _rng: object) -> str:
    """Simulated processor for GPQA prompts: rule-based letter extraction of the attempt."""
    m = re.search(r"YOUR TASK.*?Attempt: (.*)\Z", req.last_user_text, re.DOTALL)
    letter = extract_gpqa(m.group(1)) if m else None
    return letter or "-1"


def mock_responders(priority: int = 10) -> list[MockResponder]:
    """MockLLM responders that answer the processor prompts with the rule-based logic.

    Not registered at import time; the s1 mock module (or a test) registers them where needed.
    """
    return [
        regex_responder(
            "s1/processor-options",
            r"extract the student's answer\. If it is equivalent",
            _mock_option_index,
            where="user",
            priority=priority,
        ),
        regex_responder(
            "s1/processor-choice",
            r"extract which choice among A, B, C, D the student picked",
            _mock_choice_letter,
            where="user",
            priority=priority,
        ),
    ]


def answer_counts(benchmark: str, texts: Sequence[str]) -> Counter[str]:
    """Counter of rule-based extracted answers (normalised for MATH), for majority voting."""
    kind = benchmark_kind(benchmark)
    out: Counter[str] = Counter()
    for t in texts:
        a = extract_answer(kind, t)
        if a is not None:
            out[normalize_math_answer(a) if kind == MATH else a] += 1
    return out


__all__ = [
    "AIME_EXTRACTION_TEMPLATE",
    "ANSWER_DELIMITERS",
    "EXTRACTOR_PROMPT_VERSION",
    "GPQA_EXTRACTION_TEMPLATE",
    "MATH_EXTRACTION_TEMPLATE",
    "PROCESSOR_MAX_TOKENS",
    "PROCESSOR_MODEL",
    "PROCESSOR_TEMPERATURE",
    "GradeResult",
    "LLMAnswerExtractor",
    "answer_counts",
    "answer_tail",
    "benchmark_kind",
    "extract_aime",
    "extract_answer",
    "extract_gpqa",
    "extract_math",
    "is_correct",
    "last_boxed",
    "math_equal",
    "mock_responders",
    "normalize_answer_gold",
    "normalize_math_answer",
    "options_string",
    "split_answer_section",
    "to_number",
]
