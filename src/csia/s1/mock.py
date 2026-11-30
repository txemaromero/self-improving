"""MockLLM responders for the s1 data pipeline (``smoke`` runs and tests).

Roles are told apart by the configured model name (all deterministic given request and seed):

* teacher (``mock-teacher``): ``<think>`` trace of variable length + final answer, wrong ~25% of the time
  and occasionally malformed (no closing tag) to exercise re-sampling;
* solvers (``mock-qwen-7b`` / ``mock-qwen-32b``): answer correctly with probability 0.3 / 0.5;
* judge (grading system prompt): ``Yes`` iff the attempt's last integer equals the reference;
* domain classifier (MSC system prompt): one of a few MSC codes, by hash of the question.

Importing the module registers the responders in ``DEFAULT_REGISTRY``.
"""

from __future__ import annotations

import random
import re

from csia.core.llm import DEFAULT_REGISTRY, LLMRequest, MockResponder, regex_responder
from csia.core.repro import stable_hash

_ARITH = re.compile(r"compute \((\d+) \* (\d+)\) \+ (\d+)")
_INT = re.compile(r"-?\d+")
_SOLVER_ACCURACY = {"mock-qwen-7b": 0.3, "mock-qwen-32b": 0.5}
_DOMAIN_CODES = ["05", "11", "12", "26", "51", "60", "68", "81", "92", "97"]


def _truth(text: str) -> int | None:
    m = _ARITH.search(text)
    return None if m is None else int(m.group(1)) * int(m.group(2)) + int(m.group(3))


def _teacher(req: LLMRequest, rng: random.Random) -> str:
    q = req.last_user_text
    truth = _truth(q)
    if truth is None:
        return "<think>I am not sure.</think>I cannot solve this."
    m = _ARITH.search(q)
    assert m is not None
    a, b, c = (int(x) for x in m.groups())
    steps = [f"First multiply {a} by {b} to get {a * b}.", f"Then add {c} to obtain {a * b + c}."]
    filler = [f"Let me double check the product {a} times {b} once more." for _ in range(rng.randint(0, 30))]
    answer = truth if rng.random() > 0.25 else truth + rng.choice([-1, 1, 10])
    if rng.random() < 0.05:
        return "<think>" + " ".join(steps)  # truncated output: no closing tag
    return (
        "<think>"
        + " ".join(steps + filler + ["So the result is clear."])
        + f"</think>The answer is {answer}."
    )


def _solver(req: LLMRequest, rng: random.Random) -> str:
    truth = _truth(req.last_user_text)
    acc = _SOLVER_ACCURACY.get(req.model or "", 0.4)
    if truth is None:
        return "I do not know."
    return f"The answer is {truth if rng.random() < acc else truth + 7}."


_SECTION = re.compile(r"## Attempt\n(.*?)\n\n## Correct answer\n(.*)\Z", re.DOTALL)


def _judge(req: LLMRequest, rng: random.Random) -> str:
    m = _SECTION.search(req.last_user_text)
    if m is None:
        return "I cannot find the attempt.\nNo"
    attempt, solution = m.groups()
    nums_a, nums_s = _INT.findall(attempt), _INT.findall(solution)
    ok = bool(nums_a and nums_s and nums_a[-1] == nums_s[-1])
    return f"Comparing the final values.\n{'Yes' if ok else 'No'}"


def _domain(req: LLMRequest, rng: random.Random) -> str:
    q = req.last_user_text.split("## Classification rubrics", 1)[0]
    code = _DOMAIN_CODES[int(stable_hash(q, 8), 16) % len(_DOMAIN_CODES)]
    return f"The question is about arithmetic in this rubric.\n{code}"


RESPONDERS: tuple[MockResponder, ...] = (
    regex_responder(
        "s1/judge",
        r"^You are an AI assistant for grading a science problem",
        _judge,
        where="system",
        priority=5,
    ),
    regex_responder(
        "s1/domain", r"classifies questions into different subjects", _domain, where="system", priority=5
    ),
    MockResponder("s1/teacher", lambda r: r.model == "mock-teacher", _teacher, priority=4),
    MockResponder("s1/solver", lambda r: (r.model or "") in _SOLVER_ACCURACY, _solver, priority=4),
)


def register() -> None:
    for r in RESPONDERS:
        DEFAULT_REGISTRY.register(r)


register()
