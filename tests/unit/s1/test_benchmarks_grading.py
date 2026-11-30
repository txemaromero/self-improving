"""s1 evaluation sets and answer grading (§4.4.2, App. B.4.5): official ids/templates, offline."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import datasets
import pytest

from csia.core.config import LLMConfig
from csia.core.llm import LLMClient, LLMRequest, MockBackend, MockRegistry, regex_responder
from csia.s1.eval import benchmarks as B
from csia.s1.eval.benchmarks import load_benchmark, shuffle_gpqa_choices, synthetic_benchmark
from csia.s1.eval.grading import (
    EXTRACTOR_PROMPT_VERSION,
    GPQA_EXTRACTION_TEMPLATE,
    MATH_EXTRACTION_TEMPLATE,
    LLMAnswerExtractor,
    extract_answer,
    is_correct,
    math_equal,
    mock_responders,
    normalize_math_answer,
    split_answer_section,
)

FAST = {"retry_initial_s": 0.0, "retry_max_s": 0.0, "cache_dir": None, "max_retries": 0}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def gpqa_rows(n: int) -> list[dict[str, Any]]:
    return [
        {
            "Record ID": f"rec{i}",
            "Question": f"Question {i}?",
            "Correct Answer": f"right{i}",
            "Incorrect Answer 1": f"w1-{i}",
            "Incorrect Answer 2": f"w2-{i}",
            "Incorrect Answer 3": f"w3-{i}",
            "High-level domain": "Physics",
        }
        for i in range(n)
    ]


# ------------------------------------------------------------------------------------ benchmarks
def test_official_ids_and_templates() -> None:
    assert (B.BENCHMARKS["aime24"].hf_id, B.BENCHMARKS["aime24"].split) == (
        "simplescaling/aime24_nofigures",
        "train",
    )
    assert (B.BENCHMARKS["math500"].hf_id, B.BENCHMARKS["math500"].split) == (
        "simplescaling/openaimath",
        "test",
    )
    g = B.BENCHMARKS["gpqa_diamond"]
    assert (g.hf_id, g.config, g.split) == ("Idavidrein/gpqa", "gpqa_diamond", "train")
    assert [B.BENCHMARKS[n].expected_size for n in ("aime24", "math500", "gpqa_diamond")] == [30, 500, 198]
    assert B.GPQA_QUERY_TEMPLATE == "{Question}\n\nA) {choice1}\nB) {choice2}\nC) {choice3}\nD) {choice4}"
    assert B.canonical_benchmark("openai_math") == "math500"
    assert B.canonical_benchmark("gpqa_diamond_openai") == "gpqa_diamond"
    with pytest.raises(KeyError):
        B.canonical_benchmark("mmlu")


def test_aime_and_math_from_local_files(tmp_path: Path) -> None:
    aime = write_jsonl(
        tmp_path / "aime.jsonl",
        [{"id": "2024-I-1", "problem": "Find x.", "answer": "023"}, {"problem": "Find y.", "answer": 204}],
    )
    items = load_benchmark("aime24", path=aime)
    assert [(i.id, i.benchmark, i.question, i.answer) for i in items] == [
        ("2024-I-1", "aime24", "Find x.", "23"),
        ("aime24-01", "aime24", "Find y.", "204"),
    ]
    math = write_jsonl(
        tmp_path / "math.jsonl",
        [
            {
                "problem": "Compute 1/2.",
                "answer": "\\frac{1}{2}",
                "unique_id": "test/algebra/1.json",
                "subject": "Algebra",
            }
        ],
    )
    (m,) = load_benchmark("math500", path=math)
    assert (m.id, m.question, m.answer, m.metadata["subject"]) == (
        "test/algebra/1.json",
        "Compute 1/2.",
        "\\frac{1}{2}",
        "Algebra",
    )
    tokens = B.load_math500(path=math, control="tokens", control_n=2048)
    assert tokens[0].question == "Compute 1/2.\n\nThink for up to 2048 tokens."


def test_hub_loaders_use_official_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str | None, str | None]] = []

    def fake(
        path: str, name: str | None = None, *, split: str | None = None, **kw: Any
    ) -> list[dict[str, Any]]:
        calls.append((path, name, split))
        if path.startswith("simplescaling/aime24"):
            return [{"problem": "p", "answer": "7"}]
        if path == "simplescaling/openaimath":
            return [{"problem": "p", "answer": "7", "solution": "s"}]
        return gpqa_rows(2)

    monkeypatch.setattr(datasets, "load_dataset", fake)
    load_benchmark("aime24")
    load_benchmark("aime24_figures")
    load_benchmark("math500")
    load_benchmark("gpqa_diamond")
    assert calls == [
        ("simplescaling/aime24_nofigures", "default", "train"),
        ("simplescaling/aime24_figures", "default", "train"),
        ("simplescaling/openaimath", None, "test"),
        ("Idavidrein/gpqa", "gpqa_diamond", "train"),
    ]


def test_gpqa_shuffle_matches_official_process_docs(tmp_path: Path) -> None:
    rows = gpqa_rows(6)
    items = load_benchmark("gpqa_diamond", path=write_jsonl(tmp_path / "g.jsonl", rows), seed=0)
    # official: random.seed(0) (lm_eval.simple_evaluate) then random.shuffle per doc in dataset order
    state = random.getstate()
    try:
        random.seed(0)
        expected = []
        for r in rows:
            choices = [
                r["Incorrect Answer 1"],
                r["Incorrect Answer 2"],
                r["Incorrect Answer 3"],
                r["Correct Answer"],
            ]
            random.shuffle(choices)
            expected.append((choices, chr(65 + choices.index(r["Correct Answer"]))))
    finally:
        random.setstate(state)
    assert [(i.metadata["choices"], i.answer) for i in items] == expected
    for item, row in zip(items, rows, strict=True):
        choices = item.metadata["choices"]
        assert item.question == B.GPQA_QUERY_TEMPLATE.format(
            Question=row["Question"],
            choice1=choices[0],
            choice2=choices[1],
            choice3=choices[2],
            choice4=choices[3],
        )
        assert choices["ABCD".index(item.answer)] == row["Correct Answer"]
        assert item.metadata["question_api"].startswith(row["Question"] + "\nAnswer Choices:\n(A) ")
    again = load_benchmark("gpqa_diamond", path=tmp_path / "g.jsonl", seed=0)
    assert [i.answer for i in again] == [i.answer for i in items]
    other = shuffle_gpqa_choices(rows, seed=1)
    assert other != expected  # a different seed gives a different (but reproducible) order


def test_gpqa_per_item_shuffle_is_order_independent(tmp_path: Path) -> None:
    rows = gpqa_rows(8)
    fwd = B.load_gpqa_diamond(path=write_jsonl(tmp_path / "f.jsonl", rows), shuffle="per_item")
    rev = B.load_gpqa_diamond(path=write_jsonl(tmp_path / "r.jsonl", rows[::-1]), shuffle="per_item")
    assert {i.id: i.answer for i in fwd} == {i.id: i.answer for i in rev}
    pre = write_jsonl(
        tmp_path / "pre.jsonl",
        [{"Question": "Q", "choice1": "a", "choice2": "b", "choice3": "c", "choice4": "d", "answer": "C"}],
    )
    (p,) = B.load_gpqa_diamond(path=pre)
    assert p.answer == "C" and p.question == "Q\n\nA) a\nB) b\nC) c\nD) d" and p.metadata["preshuffled"]


def test_synthetic_benchmark() -> None:
    items = synthetic_benchmark(6, seed=3)
    assert items == synthetic_benchmark(6, seed=3)
    assert items != synthetic_benchmark(6, seed=4)
    assert [i.benchmark for i in items] == ["aime24", "gpqa_diamond"] * 3
    for item in items:
        assert item.metadata["synthetic"] is True
        a, b, c = map(int, re.match(r"Compute \((\d+) \* (\d+)\) \+ (\d+)\.", item.question).groups())
        assert a * b + c == item.metadata["value"] <= 999
        if item.benchmark == "aime24":
            assert item.answer == str(a * b + c)
        else:
            assert item.metadata["choices"]["ABCD".index(item.answer)] == str(a * b + c)
            assert len(set(item.metadata["choices"])) == 4
        assert is_correct(item.benchmark, f"Answer: {item.answer}", item.answer)
    assert {i.benchmark for i in synthetic_benchmark(3, kinds=("aime24",))} == {"aime24"}
    with pytest.raises(ValueError):
        synthetic_benchmark(2, kinds=("math500",))


# --------------------------------------------------------------------------------------- grading
MATH_CASES = [
    (r"so $\boxed{\frac{1}{2}}$", "0.5", True),
    (r"\boxed{0.5}", r"\frac12", True),
    (r"\boxed{\dfrac{3}{4}}", r"\frac34", True),
    (r"\boxed{\tfrac{3}{4}}", "3/4", True),
    (r"\boxed{\text{(A)}}", r"\text{(A)}", True),
    (r"\boxed{(A)}", r"\text{(A)}", True),
    (r"\boxed{10\text{ inches}}", "10", True),
    (r"\boxed{12 \text{cm}}", "12", True),
    (r"\boxed{30^\circ}", "30", True),
    (r"\boxed{30^{\circ}}", "30", True),
    (r"\boxed{1,000,000}", "1000000", True),
    (r"\boxed{11,\! 111,\! 111,\! 100}", "11111111100", True),
    (r"\boxed{-5}", "-5", True),
    (r"\boxed{-\frac{1}{2}}", "-0.5", True),
    (r"\boxed{-5}", "5", False),
    (r"first \boxed{3} then \boxed{4}", "4", True),
    (r"first \boxed{3} then \boxed{4}", "3", False),
    (r"\boxed{\left( 1, -2 \right)}", "(1,-2)", True),
    (r"\boxed{(1,-2)}", "(-2,1)", False),
    (r"\boxed{1, -2}", "-2,1", True),
    (r"\boxed{x = 5}", "5", True),
    (r"\boxed{\sqrt3}", r"\sqrt{3}", True),
    (r"\boxed{\frac{\sqrt{3}}{2}}", r"\dfrac{\sqrt3}{2}", True),
    (r"\boxed{0.333}", r"\frac{1}{3}", False),
    (r"\boxed{5\%}", "5", True),
    (r"\boxed{\$18.90}", "18.9", True),
    (r"\boxed{\text{Navin}}", r"\text{navin}", True),
    ("Answer: \\frac{1}{2}", "\\frac12", True),
    ("Answer: $\\frac{1}{2}$.", "0.5", True),
    ("The final answer is $12$. I hope it is correct.", "12", True),
    ("<|im_start|>think\n\\boxed{7}\n<|im_start|>answer\nAnswer: 8", "8", True),
    ("no final answer here", "8", False),
]


@pytest.mark.parametrize(("text", "gold", "expected"), MATH_CASES)
def test_math500_equivalence(text: str, gold: str, expected: bool) -> None:
    assert is_correct("math500", text, gold) is expected


AIME_CASES = [
    (r"<|im_start|>think\nmaybe 7\n<|im_start|>answer\n\boxed{023}", "23", "23"),
    ("Answer: 204. Since 2+3=5 we are done", "204", "204"),
    ("**Final Answer:** 17", "17", "17"),
    (r"so $\boxed{12^{\mathrm{th}}}$", "12", "12"),
    (r"\boxed{x = 75}", "75", "75"),
    ("We get 17 and then 33", "33", "33"),
    (r"\boxed{1000}", None, "0"),
    ("Answer: -5", None, "5"),
    ("nothing numeric", None, "1"),
]


@pytest.mark.parametrize(("text", "expected", "gold"), AIME_CASES)
def test_aime_extraction(text: str, expected: str | None, gold: str) -> None:
    assert extract_answer("aime24", text) == expected
    assert is_correct("aime24", text, gold) is (expected is not None and int(expected) == int(gold))


GPQA_CASES = [
    ("Answer: B", "B"),
    ("Answer: **A**", "A"),
    ("...Answer: D), because...", "D"),
    (r"\boxed{\text{(C)}}", "C"),
    (r"\boxed{B}", "B"),
    ("Answer: (c)", "C"),
    ("long reasoning\n\nD", "D"),
    ("Thus the correct answer is (C).", "C"),
    ("Answer: a mixture of both", None),
    ("I cannot decide.", None),
]


@pytest.mark.parametrize(("text", "expected"), GPQA_CASES)
def test_gpqa_extraction(text: str, expected: str | None) -> None:
    assert extract_answer("gpqa_diamond", text) == expected


def test_grading_helpers() -> None:
    assert split_answer_section("<|im_start|>think\nx\n<|im_start|>answer\nfinal") == "final"
    assert split_answer_section("<|im_start|>assistant\nfinal") == "final"
    assert normalize_math_answer(r"\left[ 2, 3 \right)") == "[2,3)"
    assert normalize_math_answer(r"\frac{1}{2}") == normalize_math_answer("1/2") == r"\frac{1}{2}"
    assert math_equal("0.50", r"\frac{1}{2}")
    assert not math_equal("0.5", r"\frac{1}{2}", numeric=False)
    assert not is_correct("gpqa_diamond", "no idea", "A")
    assert is_correct("gpqa_diamond", "no idea", "A", gpqa_fallback_letter="A")  # official default-to-A
    assert is_correct("aime24", "Answer: 042", "42") and is_correct("aime", "Answer: 42", "042")


# ------------------------------------------------------------------------------- LLM processor
def extractor(registry: MockRegistry, **kw: Any) -> tuple[LLMAnswerExtractor, MockBackend]:
    backend = MockBackend(registry)
    return LLMAnswerExtractor(LLMClient(LLMConfig(**FAST), backend=backend), **kw), backend


def test_llm_extractor_skips_llm_when_rules_decide() -> None:
    ex, backend = extractor(MockRegistry())
    assert ex.grade("aime24", r"\boxed{023}", "23").method == "rule"
    assert ex.grade("gpqa_diamond", "Answer: B", "B").correct
    assert ex.grade("math500", r"\boxed{\dfrac{1}{2}}", "0.5").correct
    assert backend.calls == 0


def test_llm_extractor_math_uses_processor_and_falls_back() -> None:
    reg = MockRegistry()
    reg.register(regex_responder("yes", r"Attempt: one half", lambda _r, _g: "1", where="user"))
    reg.register(regex_responder("no", r"Attempt: seven", lambda _r, _g: "-1", where="user"))
    reg.register(
        regex_responder("junk", r"Attempt: weird", lambda _r, _g: "the answer matches", where="user")
    )
    ex, backend = extractor(reg)
    ok = ex.grade("math500", "Answer: one half", "\\frac{1}{2}")
    assert (ok.correct, ok.method, ok.answer, ok.response) == (True, "llm", "\\frac{1}{2}", "1")
    no = ex.grade("math500", "Answer: seven", "8")
    assert (no.correct, no.method) == (False, "llm")
    junk = ex.grade("math500", "Answer: weird 8", "8")
    assert junk.method == "fallback" and junk.error is not None and not junk.correct
    assert backend.calls == 3
    req = ex.build_request("math500", "Answer: one half", "\\frac{1}{2}")
    assert isinstance(req, LLMRequest)
    assert req.last_user_text.endswith("Options: ['\\frac{1}{2}']\n    Attempt: one half")
    assert req.last_user_text.startswith(MATH_EXTRACTION_TEMPLATE.split("%(expression1)s")[0])
    assert req.temperature == 0.5 and req.max_tokens == 1024 and EXTRACTOR_PROMPT_VERSION


def test_llm_extractor_gpqa_and_errors() -> None:
    reg = MockRegistry()
    reg.register(regex_responder("letter", r"Elephant", lambda _r, _g: "B", where="user"))
    ex, _ = extractor(reg)
    q = "Which animal?\nAnswer Choices:\n(A) Dinosaur\n(B) Elephant\n(C) Cat\n(D) Dog"
    res = ex.grade("gpqa_diamond", "The answer is therefore the Elephant.", "B", question=q)
    assert (res.correct, res.answer, res.method) == (True, "B", "llm")
    req = ex.build_request("gpqa_diamond", "The answer is therefore the Elephant.", "B", question=q)
    assert req is not None and req.last_user_text.startswith(
        GPQA_EXTRACTION_TEMPLATE.split("%(expression1)s")[0]
    )
    assert "(A) 7 \n(B) 8 \n" in GPQA_EXTRACTION_TEMPLATE  # official trailing spaces kept

    class Broken(MockBackend):
        async def generate(self, request: LLMRequest) -> Any:
            raise RuntimeError("processor down")

    broken = LLMAnswerExtractor(LLMClient(LLMConfig(**FAST), backend=Broken()))
    res = broken.grade("math500", "Answer: one half", "\\frac{1}{2}")
    assert (res.method, res.correct, res.error) == ("fallback", False, "processor down")


def test_mock_responders_grade_like_rules() -> None:
    reg = MockRegistry()
    for r in mock_responders():
        reg.register(r)
    ex, backend = extractor(reg, rule_first=False)
    records = [
        ("math500", r"\boxed{\dfrac{1}{2}}", "0.5", None),
        ("math500", r"\boxed{3}", "4", None),
        ("aime24", r"\boxed{x=75}", "75", None),
        ("gpqa_diamond", "so the answer is (C).", "C", "Q\nAnswer Choices:\n(A) a\n(B) b\n(C) c\n(D) d"),
    ]
    results = ex.grade_many(records)
    assert [r.correct for r in results] == [True, False, True, True]
    # both answers are digits for the 2nd record: the official shortcut skips the processor
    assert [r.method for r in results] == ["llm", "rule", "llm", "llm"] and backend.calls == 3


def test_llm_scorer_plugs_into_evaluation_and_majority_vote() -> None:
    # Regression: with `eval.answer_extractor: llm` the pipeline passed the extractor object where a
    # (benchmark, text) callable was expected (TypeError at paper scale) and the settings ignored it.
    from csia.core.infer import Sample
    from csia.s1.data.schema import EvalItem
    from csia.s1.eval.run import MajorityConfig, majority_curve

    reg = MockRegistry()
    reg.register(regex_responder("letter", r"Elephant", lambda _r, _g: "B", where="user"))
    ex, backend = extractor(reg)
    q = "Which animal?\nAnswer Choices:\n(A) Dinosaur\n(B) Elephant\n(C) Cat\n(D) Dog"
    item = EvalItem("g1", "gpqa_diamond", q, "B")
    assert ex.score(item, "The answer is therefore the Elephant.")  # the question reaches the processor
    assert backend.calls == 1

    class Gen:
        def generate(self, prompts: list[str], params: Any) -> list[list[Sample]]:
            texts = ["Answer: B", "Answer: B", "Answer: C"]
            return [[Sample(texts[i], 2, "stop", None, (1, 1)) for i in range(params.n)] for _ in prompts]

    rows = majority_curve(Gen(), [item], MajorityConfig(n_samples=3, ks=[1, 3]), extract_answer, ex.score)
    assert [(r["k"], r["accuracy"]) for r in rows] == [(1, 1.0), (3, 1.0)]
    assert ex.counts["llm"] == 1 and ex.counts["rule"] == 2  # the two voted answers


def test_pipeline_refuses_an_unpriced_processor_under_a_usd_budget() -> None:
    # With an unpriced model the budget rejects every call and grading would silently use the rules.
    from csia.core.config import load_config
    from csia.s1.config import S1RunConfig
    from csia.s1.pipeline import answer_processor

    smoke = Path(__file__).resolve().parents[3] / "configs" / "s1" / "s1k_smoke.yaml"
    assert answer_processor(load_config(smoke, S1RunConfig)) is None  # rules
    unpriced = [
        "eval.answer_extractor=llm",
        "eval.extractor_llm.backend=openai",
        "eval.extractor_llm.model=gpt-4o-mini",
        "cost.budget_usd=10",
    ]
    with pytest.raises(ValueError, match="no price for 'gpt-4o-mini'"):
        answer_processor(load_config(smoke, S1RunConfig, unpriced))
    mock = ["eval.answer_extractor=llm", "eval.extractor_llm.model=gpt-4o-mini", "cost.budget_usd=10"]
    assert answer_processor(load_config(smoke, S1RunConfig, mock)) is not None  # a mock never costs money
