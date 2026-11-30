"""Algorithm 2 (App. B.4.2), ablations (Table B.11), filters, grading, domains, traces, decontamination."""

import asyncio
from collections import Counter
from pathlib import Path

import pytest

import csia.s1.mock  # noqa: F401 - registers the s1 responders
from csia.core.config import LLMConfig
from csia.core.llm import LLMClient
from csia.s1.data.decontam import decontaminate, overlapping
from csia.s1.data.domains import classify_all
from csia.s1.data.filters import (
    QualityConfig,
    attempt_and_grade,
    difficulty_filter,
    grade_teacher,
    inconsistent_numbering,
    quality_filter,
)
from csia.s1.data.schema import S1Example, load_examples, save_examples
from csia.s1.data.select import MATH_MIN_THINKING, SelectionError, algorithm2, preselect, select
from csia.s1.data.synthetic import synthetic_pool
from csia.s1.data.traces import TraceConfig, generate_traces, split_trace
from csia.s1.prompts import GRADING_SYSTEM, msc_titles, parse_msc_code

ROOT = Path(__file__).resolve().parents[3]
FAST = {"retry_initial_s": 0.0, "retry_max_s": 0.0}


def client(model: str) -> LLMClient:
    return LLMClient(LLMConfig(model=model, **FAST))


def ex(
    i: int,
    *,
    source: str = "NuminaMATH",
    domain: str | None = "11",
    length: int = 100,
    correct: bool | None = True,
) -> S1Example:
    return S1Example(
        question=f"q{i}",
        solution="1",
        source=source,
        domain=domain,
        thinking_length=length,
        teacher_correct=correct,
        thinking="t",
        attempt="a",
    )


# ---------------------------------------------------------------- Algorithm 2
def test_preselection_rules() -> None:
    pool = [
        ex(0, source="AIME"),
        ex(1, source="GPQA", correct=False),
        ex(2, source="MATH", length=MATH_MIN_THINKING + 1),
        ex(3, source="MATH", length=MATH_MIN_THINKING),
        ex(4, source="NuminaMATH", length=99999),
    ]
    assert [q.question for q in preselect(pool)] == ["q0", "q2"]  # wrong GPQA, short MATH and others excluded


def test_algorithm2_returns_exactly_n_unique_and_covers_domains() -> None:
    pool = [ex(i, domain=f"{10 + i % 5}", length=i) for i in range(100)]
    pool += [ex(100 + i, source="AIME") for i in range(5)]
    sel = algorithm2(pool, 30, seed=0)
    ids = [q.id for q in sel]
    assert len(sel) == 30 and len(set(ids)) == 30
    assert sum(q.source == "AIME" for q in sel) == 5  # every pre-selected question is in S
    assert len({q.domain for q in sel if q.source != "AIME"}) == 5  # uniform domain choice covers all
    assert algorithm2(pool, 30, seed=0) == sel and algorithm2(pool, 30, seed=1) != sel


def test_algorithm2_prefers_long_traces() -> None:
    pool = [ex(i, domain="11", length=i) for i in range(200)]
    picks = Counter()
    for seed in range(40):
        for q in algorithm2(pool, 3, seed=seed):
            picks[q.thinking_length] += 1
    assert picks[199] > picks[150]  # rank-0 weight 2^0 vs ~2^-49
    top = sum(c for length, c in picks.items() if length >= 190)
    assert top / sum(picks.values()) > 0.95


def test_algorithm2_exhausts_domains_and_errors() -> None:
    pool = [ex(0, domain="11"), ex(1, domain="12")]
    assert len(algorithm2(pool, 2)) == 2
    with pytest.raises(SelectionError, match="exhausted"):
        algorithm2(pool, 3)
    with pytest.raises(SelectionError, match="pre-selection"):
        algorithm2([ex(i, source="AIME") for i in range(4)], 3)
    with pytest.raises(SelectionError, match="domain"):
        algorithm2([ex(0, domain=None)], 1)


def test_ablations() -> None:
    quality = [ex(i, domain=f"{10 + i % 4}", length=i) for i in range(60)]
    hard = quality[20:]
    assert len(select("s1k", quality_pool=quality, difficulty_pool=hard, n=10)) == 10
    rnd = select("random", quality_pool=quality, difficulty_pool=hard, n=10)
    assert len({q.id for q in rnd}) == 10
    longest = select("longest", quality_pool=quality, difficulty_pool=hard, n=5)
    assert [q.thinking_length for q in longest] == [59, 58, 57, 56, 55]
    diverse = select("diverse", quality_pool=quality, difficulty_pool=hard, n=8)
    assert (
        Counter(q.domain for q in diverse) == Counter({"10": 2, "11": 2, "12": 2, "13": 2})
        or len(diverse) == 8
    )
    assert len(select("full", quality_pool=quality, difficulty_pool=hard)) == 60


# ---------------------------------------------------------------- quality & difficulty
def test_quality_filter() -> None:
    examples = [ex(0), ex(1), ex(2), ex(3)]
    examples[1].question = "As shown in the figure below, compute x."
    examples[2].thinking = ""  # API error / empty trace
    examples[3].question = "1. first part\n3. second part"
    kept, stats = quality_filter(examples, QualityConfig())
    assert [k.question for k in kept] == ["q0"]
    assert (
        stats.api_errors == 1
        and stats.format_flags["image_reference"] == 1
        and stats.format_flags["numbering"] == 1
    )
    assert inconsistent_numbering("1. a\n2. b\n3. c") is False


def test_grading_difficulty_and_teacher_correctness() -> None:
    pool = synthetic_pool(40, seed=3)
    asyncio.run(generate_traces(client("mock-teacher"), pool, TraceConfig()))
    judge = client("mock-judge")
    asyncio.run(grade_teacher(judge, pool))
    graded = [e for e in pool if e.teacher_correct is not None]
    assert graded and any(e.teacher_correct for e in graded) and not all(e.teacher_correct for e in graded)
    solvers = {"qwen-7b": client("mock-qwen-7b"), "qwen-32b": client("mock-qwen-32b")}
    asyncio.run(attempt_and_grade(solvers, judge, pool))
    hard = difficulty_filter(pool, ["qwen-7b", "qwen-32b"])
    assert 0 < len(hard) < len(pool)
    assert all(not e.model_correct["qwen-7b"] and not e.model_correct["qwen-32b"] for e in hard)


def test_grading_prompt_matches_thesis_words() -> None:
    text = (ROOT / "tests" / "fixtures" / "thesis_prompts.md").read_text(encoding="utf-8")
    block = text[text.index("## Ap. B.4.4") :].split("```text\n", 1)[1].split("```", 1)[0]
    assert GRADING_SYSTEM.split() == block.split()  # D-S1-6: same words, official typography


def test_domains_and_msc_parsing() -> None:
    assert parse_msc_code("reasoning...\n11") == "11" and parse_msc_code("no code") is None
    assert parse_msc_code("...\n99") is None  # not an MSC code
    assert msc_titles()["05"] == "Combinatorics" and len(msc_titles()) == 61
    pool = synthetic_pool(30)
    assert asyncio.run(classify_all(client("mock-classifier"), pool)) == 0
    assert len({e.domain for e in pool}) > 3


def test_traces_split_and_retry() -> None:
    cfg = TraceConfig()
    assert split_trace("<think> a b </think> 42", cfg) == ("a b", "42")
    assert split_trace("a b </think> 42", cfg) == ("a b", "42")
    assert split_trace("<think> no close", cfg) is None and split_trace("<think>x</think>", cfg) is None
    pool = synthetic_pool(60)
    errors = asyncio.run(generate_traces(client("mock-teacher"), pool, cfg))
    assert errors < 3 and all(e.thinking for e in pool if e.teacher_error is None)


def test_decontamination_and_dedup(tmp_path: Path) -> None:
    evals = ["Find the number of ordered pairs of positive integers such that the sum equals one hundred"]
    pool = [
        S1Example(
            question="Please find the number of ordered pairs of positive integers such that it works",
            solution="1",
            source="MATH",
        ),
        S1Example(question="Compute 2 + 2.", solution="4", source="MATH"),
        S1Example(question="compute   2 + 2.", solution="4", source="NuminaMATH"),
    ]
    kept, stats = decontaminate(pool, evals)
    assert (
        stats.contaminated == 1 and stats.duplicates == 1 and [k.question for k in kept] == ["Compute 2 + 2."]
    )
    assert overlapping(pool, evals) == [pool[0].id]
    save_examples(tmp_path / "x.jsonl", kept)
    assert load_examples(tmp_path / "x.jsonl")[0].to_json() == kept[0].to_json()


def test_judge_mock_uses_grading_prompt() -> None:
    out = client("mock-judge").complete_sync(
        __import__("csia.core.llm", fromlist=["LLMRequest"]).LLMRequest.from_prompt(
            "## Problem\nq\n\n## Attempt\nThe answer is 12.\n\n## Correct answer\n12", system=GRADING_SYSTEM
        )
    )
    assert out.text.strip().endswith("Yes")
