"""Protected MATH answer grader for the r1_zero output format (own implementation, csia).

This file is part of the protected evaluator of the grpo environment: the executor never sees or edits it
(thesis §4.2.1, L2985–2987: "we keep all validation-related code in a separate file that the automated
executor cannot access or modify"). The editable training reward (``drgrpo_grader.py``) starts as a copy of
the same logic and may be changed by ideas; this copy may not.

Response format. The r1_zero prompt ends with ``Assistant: <think>``, so a well-formed completion is
``<reasoning> </think> <answer> FINAL </answer>``; ``FINAL`` may be wrapped in ``\\boxed{...}``. A response is
*formatted* when it contains ``</think>`` followed (whitespace allowed) by ``<answer>...</answer>``; only
formatted responses can be correct, and there is no reward for format alone.

Equivalence is decided, in order, by: normalised string equality; exact rational comparison of numbers,
decimals and simple fractions; element-wise comparison of tuples, intervals and comma-separated lists; and a
numeric comparison of simple symbolic expressions through SymPy. Model output is never passed to ``eval``
unless it consists only of whitelisted tokens (digits, single-letter variables, a few function names,
operators and parentheses) and is evaluated with empty builtins: the policy is trained by candidate code,
so its outputs are untrusted.
"""

from __future__ import annotations

import itertools
import math
import random
import re
import signal
import threading
from fractions import Fraction

# ----------------------------------------------------------------------------- extraction
ANSWER_RE = re.compile(r"</think>\s*<answer>(.*?)</answer>", re.DOTALL)
_BOXED_RE = re.compile(r"\\(?:boxed|fbox)\s*")


def _match_brace(s: str, start: int) -> int:
    """Index of the brace closing the one at ``s[start]`` (``-1`` if unbalanced)."""
    depth = 0
    for i in range(start, len(s)):
        c = s[i]
        if c == "{" and (i == 0 or s[i - 1] != "\\"):
            depth += 1
        elif c == "}" and (i == 0 or s[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return i
    return -1


def last_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` / ``\\fbox{...}`` (or ``\\boxed 5``) in ``text``."""
    matches = list(_BOXED_RE.finditer(text))
    for m in reversed(matches):
        j = m.end()
        if j < len(text) and text[j] == "{":
            k = _match_brace(text, j)
            if k > j:
                return text[j + 1 : k]
        else:
            tail = re.match(r"([^\s$]+)", text[j:])
            if tail:
                return tail.group(1)
    return None


def extract_r1_answer(response: str) -> tuple[bool, str | None]:
    """``(formatted, answer)`` of an r1_zero completion; the last ``<answer>`` block counts."""
    matches = list(ANSWER_RE.finditer(response))
    if not matches:
        return False, None
    answer = matches[-1].group(1).strip()
    if "\\boxed" in answer or "\\fbox" in answer:
        boxed = last_boxed(answer)
        if boxed is None:
            return True, None
        answer = boxed.strip()
    return True, answer


# ----------------------------------------------------------------------------- normalisation
_TEXT_COMMANDS = ("text", "textbf", "textit", "textrm", "mathrm", "mathbf", "mbox", "operatorname")
_UNIT_WORDS = (
    "square units",
    "sq units",
    "cubic units",
    "units",
    "unit",
    "degrees",
    "degree",
    "centimeters",
    "centimeter",
    "cm",
    "meters",
    "meter",
    "kilometers",
    "km",
    "inches",
    "feet",
    "foot",
    "ft",
    "yards",
    "miles",
    "seconds",
    "minutes",
    "hours",
    "days",
    "years",
    "dollars",
    "cents",
    "mph",
)
_UNIT_RE = re.compile(r"^(.*?\d[^a-zA-Z]*?)\s*(?:" + "|".join(re.escape(u) for u in _UNIT_WORDS) + r")\.?$")


def _unwrap_command(s: str, cmd: str) -> str:
    """Replace every ``\\cmd{X}`` by ``X`` (brace-matched)."""
    pat = "\\" + cmd + "{"
    while True:
        i = s.find(pat)
        if i < 0:
            return s
        j = i + len(pat) - 1
        k = _match_brace(s, j)
        if k < 0:
            return s
        s = s[:i] + s[j + 1 : k] + s[k + 1 :]


def _fix_shorthand(s: str) -> str:
    """``\\frac12`` -> ``\\frac{1}{2}``, ``\\frac1{2}`` -> ``\\frac{1}{2}``, ``\\sqrt2`` -> ``\\sqrt{2}``."""
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    return s


def normalize_answer(answer: str) -> str:
    """Canonical string form of a final answer (applied to both prediction and reference)."""
    s = answer.strip()
    s = s.strip("$")
    for tok in (
        "\\(",
        "\\)",
        "\\[",
        "\\]",
        "\\displaystyle",
        "\\left",
        "\\right",
        "\\!",
        "\\,",
        "\\;",
        "\\:",
    ):
        s = s.replace(tok, "")
    s = s.replace("\\ ", " ").replace("~", " ")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for cmd in _TEXT_COMMANDS:
        s = _unwrap_command(s, cmd)
    for tok in ("^{\\circ}", "^\\circ", "\\circ", "°", "\\%", "%", "\\$"):
        s = s.replace(tok, "")
    s = s.strip()
    m = _UNIT_RE.match(s)
    if m:
        s = m.group(1)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)  # "x = 5" -> "5"
    s = s.rstrip(".").strip()
    s = re.sub(r"\s+", "", s)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    s = _fix_shorthand(s)
    s = re.sub(r"(?<![\d.])\.(\d)", r"0.\1", s)  # ".5" -> "0.5"
    while len(s) >= 2 and s[0] == "{" and _match_brace(s, 0) == len(s) - 1:
        s = s[1:-1]
    return s


# ----------------------------------------------------------------------------- comparison
_NUM_RE = re.compile(r"[-+]?(\d+(\.\d*)?|\.\d+)")
_FRAC_RE = re.compile(r"([-+]?)\\frac\{([-+]?\d+(?:\.\d+)?)\}\{([-+]?\d+(?:\.\d+)?)\}")
_SLASH_RE = re.compile(r"([-+]?\d+(?:\.\d+)?)/([-+]?\d+(?:\.\d+)?)")


def to_fraction(s: str) -> Fraction | None:
    """Exact value of an integer, decimal, ``a/b`` or ``\\frac{a}{b}`` string (else ``None``)."""
    try:
        if _NUM_RE.fullmatch(s):
            return Fraction(s)
        m = _FRAC_RE.fullmatch(s)
        if m:
            value = Fraction(m.group(2)) / Fraction(m.group(3))
            return -value if m.group(1) == "-" else value
        m = _SLASH_RE.fullmatch(s)
        if m:
            return Fraction(m.group(1)) / Fraction(m.group(2))
    except (ValueError, ZeroDivisionError):
        return None
    return None


def split_top_level(s: str) -> list[str]:
    """Split on commas that are not nested inside brackets or braces."""
    parts, depth, cur = [], 0, []
    for c in s:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    parts.append("".join(cur))
    return parts


_FUNCS = {"sqrt", "pi", "log", "ln", "exp", "sin", "cos", "tan", "oo"}
_LATEX_SIMPLE = {
    "\\cdot": "*",
    "\\times": "*",
    "\\div": "/",
    "\\pi": " pi ",
    "\\infty": " oo ",
    "\\ln": " log ",
    "\\log": " log ",
    "\\exp": " exp ",
    "\\sin": " sin ",
    "\\cos": " cos ",
    "\\tan": " tan ",
}


def _latex_to_expr(s: str, depth: int = 0) -> str | None:
    """Convert a small LaTeX subset to a SymPy-parsable string; ``None`` if anything else appears."""
    if depth > 8:
        return None
    out = []
    i = 0
    while i < len(s):
        if s.startswith("\\frac{", i):
            j = i + len("\\frac")
            k = _match_brace(s, j)
            if k < 0 or k + 1 >= len(s) or s[k + 1] != "{":
                return None
            k2 = _match_brace(s, k + 1)
            if k2 < 0:
                return None
            num = _latex_to_expr(s[j + 1 : k], depth + 1)
            den = _latex_to_expr(s[k + 2 : k2], depth + 1)
            if num is None or den is None:
                return None
            out.append(f"(({num})/({den}))")
            i = k2 + 1
            continue
        if s.startswith("\\sqrt", i):
            j = i + len("\\sqrt")
            index = None
            if j < len(s) and s[j] == "[":
                close = s.find("]", j)
                if close < 0:
                    return None
                index = _latex_to_expr(s[j + 1 : close], depth + 1)
                if index is None:
                    return None
                j = close + 1
            if j >= len(s) or s[j] != "{":
                return None
            k = _match_brace(s, j)
            if k < 0:
                return None
            inner = _latex_to_expr(s[j + 1 : k], depth + 1)
            if inner is None:
                return None
            out.append(f"(({inner})**(1/({index})))" if index else f"sqrt({inner})")
            i = k + 1
            continue
        matched = False
        for tok, rep in _LATEX_SIMPLE.items():
            if s.startswith(tok, i) and not (i + len(tok) < len(s) and s[i + len(tok)].isalpha()):
                out.append(rep)
                i += len(tok)
                matched = True
                break
        if matched:
            continue
        c = s[i]
        if c == "\\":
            return None
        if c == "^":
            out.append("**")
        elif c == "{":
            out.append("(")
        elif c == "}":
            out.append(")")
        else:
            out.append(c)
        i += 1
    return "".join(out)


_SAFE_CHARS = re.compile(r"^[0-9a-z+\-*/(). ]+$")


def _safe_expression(expr: str) -> bool:
    """Whitelist check before handing a string to SymPy's parser (which uses ``eval``)."""
    if len(expr) > 120 or not _SAFE_CHARS.match(expr):
        return False
    for name in re.findall(r"[a-z]+", expr):
        if len(name) > 1 and name not in _FUNCS:
            return False
    if re.search(r"(?<!\d)\.|\.(?!\d)", expr):  # dots only as decimal points
        return False
    if any(len(n) > 7 for n in re.findall(r"\d+", expr)):
        return False
    if expr.count("**") > 3:
        return False
    for m in re.finditer(r"\*\*\s*\(?\s*([0-9]+)", expr):  # no huge integer powers
        if int(m.group(1)) > 400:
            return False
    return not re.search(r"\*\*[^+\-*/]*\*\*", expr)  # no towers a**b**c


class _Timeout(Exception):
    pass


def _with_timeout(fn, seconds: float):
    """Run ``fn()`` with a SIGALRM timer when possible (POSIX main thread); otherwise run it directly."""
    if not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread():
        return fn()

    def _raise(signum, frame):
        raise _Timeout()

    old = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _sympy_numeric_equal(a: str, b: str) -> bool:
    import sympy
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    safe_globals = {
        "__builtins__": {},
        "Integer": sympy.Integer,
        "Float": sympy.Float,
        "Rational": sympy.Rational,
        "Symbol": sympy.Symbol,
        "Function": sympy.Function,
        "sqrt": sympy.sqrt,
        "pi": sympy.pi,
        "log": sympy.log,
        "ln": sympy.log,
        "exp": sympy.exp,
        "sin": sympy.sin,
        "cos": sympy.cos,
        "tan": sympy.tan,
        "oo": sympy.oo,
    }
    transformations = (*standard_transformations, implicit_multiplication_application, convert_xor)
    ea = parse_expr(a, local_dict={}, global_dict=dict(safe_globals), transformations=transformations)
    eb = parse_expr(b, local_dict={}, global_dict=dict(safe_globals), transformations=transformations)
    symbols = sorted(ea.free_symbols | eb.free_symbols, key=lambda x: x.name)
    rng = random.Random(0)
    trials = 3 if symbols else 1
    for _ in range(trials):
        subs = {s: sympy.Float(rng.uniform(0.5, 2.5)) for s in symbols}
        va = complex(sympy.N(ea.subs(subs), 30))
        vb = complex(sympy.N(eb.subs(subs), 30))
        if not (math.isfinite(va.real) and math.isfinite(vb.real)):
            return False
        if abs(va - vb) > 1e-6 * max(1.0, abs(vb)):
            return False
    return True


def symbolic_equal(a: str, b: str, timeout_s: float = 2.0) -> bool:
    ea, eb = _latex_to_expr(a), _latex_to_expr(b)
    if ea is None or eb is None or not _safe_expression(ea) or not _safe_expression(eb):
        return False
    if "oo" in ea or "oo" in eb:  # infinities only match as identical strings (handled earlier)
        return False
    try:
        return bool(_with_timeout(lambda: _sympy_numeric_equal(ea, eb), timeout_s))
    except Exception:
        return False


def _scalar_equal(p: str, g: str) -> bool:
    if p == g:
        return True
    fp, fg = to_fraction(p), to_fraction(g)
    if fp is not None and fg is not None:
        return fp == fg
    if re.fullmatch(r"[A-Za-z]+", p) and re.fullmatch(r"[A-Za-z]+", g):
        return p.lower() == g.lower()
    return symbolic_equal(p, g)


def _outer_brackets(s: str) -> tuple[str, str, str] | None:
    """``(open, inner, close)`` when ``s`` is one bracketed group such as ``(a,b)``, ``[a,b)`` or ``\\{a,b\\}``."""
    if s.startswith("\\{") and s.endswith("\\}"):
        return "\\{", s[2:-2], "\\}"
    if len(s) >= 2 and s[0] in "([" and s[-1] in ")]":
        depth = 0
        for i, c in enumerate(s):
            depth += c in "([{"
            depth -= c in ")]}"
            if depth == 0 and i < len(s) - 1:
                return None  # e.g. "(1)(2)": not a single group
        return s[0], s[1:-1], s[-1]
    return None


def _unordered_equal(pp: list[str], gp: list[str]) -> bool:
    if len(pp) != len(gp) or len(gp) > 6:
        return False
    return any(all(_scalar_equal(a, b) for a, b in zip(perm, gp)) for perm in itertools.permutations(pp))


def is_equiv(prediction: str | None, reference: str | None) -> bool:
    """Whether a predicted final answer matches the reference answer of a MATH problem."""
    if prediction is None or reference is None:
        return False
    p, g = normalize_answer(prediction), normalize_answer(reference)
    if not p or not g:
        return False
    if _scalar_equal(p, g):
        return True
    bp, bg = _outer_brackets(p), _outer_brackets(g)
    if bp is not None and bg is not None:
        pp, gp = split_top_level(bp[1]), split_top_level(bg[1])
        if bg[0] == "\\{" and bp[0] == "\\{":  # sets: order does not matter
            return _unordered_equal(pp, gp)
        if (bp[0], bp[2]) != (bg[0], bg[2]) or len(pp) != len(gp) or len(gp) < 2:
            return False  # tuples and intervals: brackets and order matter
        return all(_scalar_equal(a, b) for a, b in zip(pp, gp))
    pp, gp = split_top_level(p), split_top_level(g)
    if len(gp) > 1:  # unordered lists of solutions, e.g. "-2,3"
        return _unordered_equal(pp, gp)
    return False


# ----------------------------------------------------------------------------- reward
def grade_response(response: str, ground_truth: str) -> tuple[bool, bool]:
    """``(formatted, correct)`` for an r1_zero completion against a reference answer."""
    formatted, answer = extract_r1_answer(response)
    if not formatted:
        return False, False
    return True, is_equiv(answer, ground_truth)


def r1_zero_reward_fn_eval(response: str, ground_truth: str) -> dict[str, float]:
    """Validation reward: 1 for a formatted and correct answer, 0 otherwise."""
    formatted, correct = grade_response(response, ground_truth)
    return {
        "format_reward": 1.0 if formatted else 0.0,
        "answer_reward": 1.0 if correct else 0.0,
        "reward": 1.0 if correct else 0.0,
    }
