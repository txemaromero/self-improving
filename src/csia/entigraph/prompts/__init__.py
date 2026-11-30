"""Versioned prompt files for EntiGraph evaluation.

* ``quality_retrieval_icl.txt``: open-book RAG few-shot template, copied verbatim from the official
  implementation (github.com/ZitongYang/Synthetic_Continued_Pretraining, ``utils/prompts/``,
  Apache-2.0; see NOTICE). The thesis does not print it (Ap. A.4).
* ``*_v<N>.txt``: prompts designed for this project where the thesis gives none;
  a change of wording means a new version file, never an in-place edit.
"""

from __future__ import annotations

from importlib.resources import files


def load_prompt(name: str) -> str:
    return files(__package__).joinpath(name).read_text(encoding="utf-8")
