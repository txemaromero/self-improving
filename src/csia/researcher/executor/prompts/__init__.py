"""Prompts of the executor LLM (DECISIONS D-RES-1: our own wording; the thesis gives none, App. A.9).

The thesis only describes them: "we prompt the code execution LLM with both the idea and the baseline codebase
to sample 10 code diff files in parallel … if the generated diff file cannot be patched into the original
codebase, we provide the patch log and ask the model to revise its generation" (§4.2.2, L3005–3007).

Contract relied upon by the mock executor (``csia.researcher.mock``): both prompts contain the codebase rendered
by :func:`csia.researcher.env.base.render_codebase` verbatim and the idea between ``<idea>`` and ``</idea>``;
the revision prompt also has ``<previous_diff>…</previous_diff>`` and ``<patch_log>…</patch_log>``.

Placeholders are ``{{name}}`` and are substituted in a single pass, so values (code, ideas) are never re-scanned.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


@cache
def load_prompt(name: str) -> str:
    """Template text of ``<name>.txt`` (e.g. ``implement_v1``, ``revise_v1``)."""
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.is_file():
        known = sorted(p.stem for p in PROMPTS_DIR.glob("*.txt"))
        raise FileNotFoundError(f"no executor prompt {name!r} (known: {known})")
    return path.read_text(encoding="utf-8")


def placeholders(name: str) -> set[str]:
    return set(_PLACEHOLDER.findall(load_prompt(name)))


def render_prompt(name: str, **values: str) -> str:
    """Fill a template; every placeholder must be given and no unknown value is accepted."""
    template = load_prompt(name)
    needed = set(_PLACEHOLDER.findall(template))
    missing, unknown = needed - values.keys(), values.keys() - needed
    if missing or unknown:
        raise KeyError(f"prompt {name!r}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return _PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


__all__ = ["PROMPTS_DIR", "load_prompt", "placeholders", "render_prompt"]
