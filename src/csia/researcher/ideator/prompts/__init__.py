"""Ideator prompts (§4.5.1, App. C.1; DECISIONS D-RES-1).

The thesis gives no prompt text, only their function (verification/researcher.md (d)):

* ``ideas_v1`` — SampleIdeas: the environment's ``context()`` and a request for ``n`` ideas; "models generate
  a thinking trace followed by the natural language idea and a brief description of code changes needed for
  implementation" (L3422–3424) in the ``[Experiment]`` / ``[Code Changes]`` format of App. C.1;
* ``exploit_v1`` — ExploitVariants: "select ideas from previous epochs that outperform the baseline, append
  them to the idea generation prompt, and ask the ideator model to generate new variants combining their
  strengths" (L3302–3304); scores are shown (D-RES-13);
* ``explore_v1`` — ExploreNovel: "randomly sample ideas from previous epochs into the prompt until reaching
  the max context length, then instruct the ideator model to generate completely new ideas different from
  them" (L3304–3306); scores are not shown (D-RES-13).

The wording is ours: the official repository has no license (DECISIONS §2, D-RES-1). A directory with
``ideas.txt`` / ``exploit.txt`` / ``explore.txt`` using the same placeholders can replace them
(``ideator.prompt_dir``).

Placeholders: ``{context}``, ``{n}``; exploit adds ``{baseline}`` and ``{ideas}``; explore adds ``{ideas}``.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

NAMES = {"ideas": "ideas_v1.txt", "exploit": "exploit_v1.txt", "explore": "explore_v1.txt"}


def load_prompt(kind: str, prompt_dir: str | Path | None = None) -> str:
    if kind not in NAMES:
        raise KeyError(f"unknown ideator prompt {kind!r}; known: {sorted(NAMES)}")
    if prompt_dir is not None:
        return (Path(prompt_dir) / f"{kind}.txt").read_text(encoding="utf-8")
    return resources.files(__package__).joinpath(NAMES[kind]).read_text(encoding="utf-8")
