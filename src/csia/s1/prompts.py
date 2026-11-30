"""Prompts and chat formatting for s1.

* ``GRADING_SYSTEM``: the grading prompt of App. B.4.4 (thesis wording; checked word for word against
  tests/fixtures/thesis_prompts.md). Typography follows the official ``data/grading.txt`` of
  github.com/simplescaling/s1 (Apache-2.0), the text actually used for selection (DECISIONS D-S1-6).
* ``MSC_SYSTEM`` / ``msc_user_message``: domain classification with the Mathematics Subject
  Classification (App. B.4.2), from the official ``data/featurization.py`` (Apache-2.0); the rubric is
  ``msc.json`` from the same repository.
* ChatML formatting with the ``<|im_start|>think`` / ``<|im_start|>answer`` delimiters (App. B.4.5), as in
  the official ``data/tokenization.py`` with the Qwen2.5 chat template.
"""

from __future__ import annotations

import json
import re
from functools import cache
from importlib.resources import files

GRADING_SYSTEM = """You are an AI assistant for grading a science problem.
The user will provide you with the question itself, an attempt made by a student and the correct answer to the problem.
Your job is to judge whether the attempt is correct by comparing it with the correct answer.
If the expected solution concludes with a number or choice, there should be no ambiguity.
If the expected solution involves going through the entire reasoning process, you should judge the attempt based on whether the reasoning process is correct with correct answer if helpful.

The user will provide the attempt and the correct answer in the following format:

# Problem
{problem}

## Attempt
{attempt}

## Correct answer
{solution}

Explain your reasoning, and end your response on a new line with only "Yes" or "No" (without quotes)."""


def grading_user_message(problem: str, attempt: str, solution: str) -> str:
    """Official ``featurization.py`` user turn for grading."""
    return f"## Problem\n{problem}\n\n## Attempt\n{attempt}\n\n## Correct answer\n{solution}"


MSC_SYSTEM = (
    "You are a helpful assistant that classifies questions into different subjects based on the provided "
    "classification rubrics. You will be given a question and a list of subjects. You need to classify the "
    "question into one of the subjects. If the question has multiple subjects, you should classify the question "
    "into the most relevant subject. Explain your reasoning, and end your response on a new line with two-digit "
    "code of the subject that the question belongs to."
)


@cache
def msc_subjects() -> tuple[dict[str, object], ...]:
    data = json.loads(files("csia.s1.data").joinpath("msc.json").read_text(encoding="utf-8"))
    return tuple(data)


def msc_titles() -> dict[str, str]:
    return {str(s["code"]): str(s["title"]) for s in msc_subjects()}


def msc_user_message(question: str) -> str:
    rubric = "\n\n".join(str(s["prompt"]) for s in msc_subjects())
    return f"## Question\n{question}\n\n## Classification rubrics\n{rubric}"


_CODE = re.compile(r"(\d{2})\s*\Z")


def parse_msc_code(text: str) -> str | None:
    """Official rule: the response ends with the two-digit code; it must be a known MSC code."""
    m = _CODE.search(text.strip())
    if m is None:
        return None
    code = m.group(1)
    return code if code in msc_titles() else None


# --------------------------------------------------------------------------- ChatML (App. B.4.5)
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."  # Qwen2.5 template
THINK = "<|im_start|>think"
ANSWER = "<|im_start|>answer"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
SPECIAL_TOKENS = (IM_START, IM_END)


def chat_prefix(question: str, system: str | None = DEFAULT_SYSTEM) -> str:
    """Everything before the assistant's content (the part that is never trained on)."""
    sys_part = f"{IM_START}system\n{system}{IM_END}\n" if system else ""
    return f"{sys_part}{IM_START}user\n{question}{IM_END}\n{IM_START}assistant\n"


def assistant_content(thinking: str, attempt: str) -> str:
    """Official ``process_cot_example``: think delimiter, trace, answer delimiter, ``Answer: ...``."""
    answer = attempt if "Answer:" in attempt else "Answer: " + attempt
    return f"{THINK}\n{thinking.strip()}\n{ANSWER}\n{answer.strip()}"


def training_text(
    question: str, thinking: str, attempt: str, system: str | None = DEFAULT_SYSTEM
) -> tuple[str, str]:
    """(prompt part, completion part). The loss covers only the completion (App. B.4.5)."""
    return chat_prefix(question, system), assistant_content(thinking, attempt) + IM_END
