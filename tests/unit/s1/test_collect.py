"""s1 59K collection loaders (App. B.4.1, Table B.13): official field mappings and filters, offline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import datasets
import pytest

from csia.s1.data import collect as C
from csia.s1.data.collect import (
    SOURCES,
    TABLE_B13_TOTAL,
    XWORD_INSTRUCTION,
    check_counts,
    collect,
    load_released,
    load_source,
    source_from_source_type,
)

Key = tuple[str, str | None, str]


class FakeHub:
    """Stand-in for ``datasets.load_dataset``: in-memory rows keyed by (path, config|version, split)."""

    def __init__(self) -> None:
        self.tables: dict[Key, list[dict[str, Any]]] = {}
        self.calls: list[tuple[str, str | None, str | None, dict[str, Any]]] = []

    def add(self, path: str, config: str | None, split: str, rows: list[dict[str, Any]]) -> None:
        self.tables[(path, config, split)] = rows

    def __call__(self, path: str, name: str | None = None, *, split: str | None = None, **kw: Any) -> Any:
        self.calls.append((path, name, split, kw))
        key = (path, name or kw.get("version_tag"), str(split))
        if key not in self.tables:
            raise ConnectionError(f"offline: {key}")
        return [dict(r) for r in self.tables[key]]


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    fake = FakeHub()
    monkeypatch.setattr(datasets, "load_dataset", fake)
    return fake


def fill_empty(hub: FakeHub, name: str) -> None:
    for sub in SOURCES[name].subsets:
        for split in sub.splits:
            hub.tables.setdefault((sub.path, sub.config or sub.version_tag, split), [])


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


# ----------------------------------------------------------------------------------------- registry
def test_registry_matches_table_b13() -> None:
    expected = {
        "NuminaMATH": 30_660,
        "MATH": 11_999,
        "OlympicArena": 4_250,
        "OmniMath": 4_238,
        "AGIEval": 2_385,
        "xword": 999,
        "OlympiadBench": 896,
        "AIME": 890,
        "TheoremQA": 747,
        "USACO": 519,
        "JEEBench": 515,
        "GPQA": 348,
        "SciEval": 227,
        "LiveCodeBench": 151,
        "s1-prob": 182,
        "s1-teasers": 23,
    }
    assert {n: s.expected_count for n, s in SOURCES.items()} == expected
    assert sum(expected.values()) == TABLE_B13_TOTAL == 59_029
    assert sorted(C.OFFICIAL_ORDER) == sorted(SOURCES)
    assert SOURCES["GPQA"].gated and not SOURCES["s1-prob"].public_raw
    assert C.resolve_source("numinamath") == "NuminaMATH"
    assert C.resolve_source("AIME 1983–2021") == "AIME"
    with pytest.raises(KeyError):
        C.resolve_source("nope")


# -------------------------------------------------------------------------------- per-source mapping
def test_numinamath_keeps_aops_and_keep_list(hub: FakeHub) -> None:
    hub.add(
        "AI-MO/NuminaMath-CoT",
        None,
        "train",
        [
            {"source": "aops_forum", "problem": "P1", "solution": "S1", "messages": [{"role": "user"}]},
            {"source": "cn_k12", "problem": "P2", "solution": "S2", "messages": []},
            {"source": "olympiads", "problem": "P3", "solution": "S3", "messages": []},
        ],
    )
    hub.add("simplescaling/numinamath_500", None, "train", [{"problem": "P3"}])
    exs = load_source("NuminaMATH")
    assert [e.question for e in exs] == ["P3", "P1"]  # official order: filtered non-aops, then aops
    assert exs[0].metadata["source_type"] == "AI-MO/NuminaMath-CoT/olympiads"
    assert exs[1].solution == "S1" and exs[1].cot_type == "math" and exs[1].source == "NuminaMATH"
    assert "problem" not in exs[1].metadata and exs[1].metadata["messages"] == [{"role": "user"}]


def test_math_olympiadbench_omnimath_theoremqa_usaco_jeebench(hub: FakeHub) -> None:
    hub.add(
        "simplescaling/openaimath",
        None,
        "train",
        [{"problem": "1+1?", "solution": "2", "subject": "Algebra", "level": "Level 1", "answer": "2"}],
    )
    (m,) = load_source("MATH")
    assert (m.question, m.solution, m.metadata["source_type"]) == (
        "1+1?",
        "2",
        "simplescaling/openaimath/Algebra",
    )
    assert m.metadata["level"] == "Level 1"

    fill_empty(hub, "OlympiadBench")
    hub.add(
        "Hothan/OlympiadBench",
        "OE_TO_maths_en_COMP",
        "train",
        [{"question": "Q", "solution": ["S", "S2"], "question_type": "Open-ended", "subject": "Math"}],
    )
    (o,) = load_source("OlympiadBench")
    assert o.solution == "S" and o.metadata["source_type"] == "Hothan/OlympiadBench/Open-ended/Math"

    hub.add("KbsdJames/Omni-MATH", None, "test", [{"problem": "Q", "solution": "S", "difficulty": 7.0}])
    (om,) = load_source("OmniMath")
    assert om.metadata["source_type"] == "KbsdJames/Omni-MATH" and om.metadata["difficulty"] == 7.0

    hub.add(
        "TIGER-Lab/TheoremQA",
        None,
        "test",
        [
            {"Question": "Q1", "Answer": 3, "Answer_type": "integer", "Picture": None},
            {"Question": "Q2", "Answer": 4, "Answer_type": "integer", "Picture": "img.png"},
        ],
    )
    (t,) = load_source("TheoremQA")
    assert t.solution == "3" and t.metadata["source_type"] == "TIGER-Lab/TheoremQA/integer"

    hub.add("codegenning/usacobench_formatted", None, "test", [{"question": "  code  ", "tests": []}])
    (u,) = load_source("USACO")
    assert (u.question, u.solution, u.cot_type) == ("code", None, "coding")

    hub.add(
        "daman1209arora/jeebench",
        None,
        "test",
        [
            {"question": "C", "gold": "A", "subject": "chem", "type": "MCQ"},
            {"question": "P", "gold": "2", "subject": "phy", "type": "Integer"},
        ],
    )
    chem, phy = load_source("JEEBench")
    assert (chem.cot_type, chem.solution, chem.metadata["source_type"]) == (
        "science",
        "A",
        "daman1209arora/jeebench/chem",
    )
    assert phy.cot_type == "math"


def test_olympic_arena_filters_and_order(hub: FakeHub) -> None:
    fill_empty(hub, "OlympicArena")

    def row(problem: str, subject: str, lang: str = "EN", modality: str = "text-only") -> dict[str, Any]:
        return {
            "problem": problem,
            "solution": "s",
            "subject": subject,
            "language": lang,
            "modality": modality,
        }

    hub.add("GAIR/OlympicArena", "Math", "test", [row("m1", "Math"), row("zh", "Math", lang="ZH")])
    hub.add("GAIR/OlympicArena", "Math", "val", [row("m2", "Math")])
    hub.add("GAIR/OlympicArena", "CS", "test", [row("cs", "CS")])
    hub.add("GAIR/OlympicArena", "Physics", "test", [row("img", "Physics", modality="multi-modal")])
    hub.add("GAIR/OlympicArena", "Biology", "test", [row("bio", "Biology")])
    exs = load_source("OlympicArena")
    assert [e.question for e in exs] == ["m1", "bio", "cs", "m2"]  # all test splits, then val
    assert [e.cot_type for e in exs] == ["math", "science", "coding", "math"]
    assert exs[1].metadata["source_type"] == "GAIR/OlympicArena/Biology"


def test_agieval_passages_level5_and_splits(hub: FakeHub) -> None:
    fill_empty(hub, "AGIEval")
    hub.add(
        "baber/agieval",
        "sat_en",
        "test",
        [{"passage": "Passage.", "question": "Q?", "options": ["(A) x", "(B) y"], "solution": "A"}],
    )
    hub.add(
        "baber/agieval",
        "lsat_ar",
        "few_shot",
        [{"passage": "", "question": "L?", "options": ["(A) 1"], "solution": "A"}],
    )
    hub.add("baber/agieval", "aqua_rat", "test", [{"question": "AQ", "options": ["(A) 1"], "solution": "s"}])
    hub.add(
        "baber/agieval",
        "math_agieval",
        "test",
        [
            {"question": "hard", "solution": "s", "level": 5},
            {"question": "easy", "solution": "s", "level": 4},
        ],
    )
    exs = {e.metadata["source_type"]: e for e in load_source("AGIEval")}
    # official quirk: (passage + "\n\n").strip() removes the separator again
    assert exs["baber/agieval/sat_en"].question == "Passage.Q?\n(A) x\n(B) y"
    assert exs["baber/agieval/sat_en"].cot_type == "english"
    assert exs["baber/agieval/lsat_ar"].question == "L?\n(A) 1"
    assert exs["baber/agieval/aqua_rat"].question == "AQ"  # options not appended (official)
    assert exs["baber/agieval/math_agieval"].question == "hard"
    assert len(exs) == 4


def test_xword_aime_years_and_select(hub: FakeHub) -> None:
    hub.add(
        "0xharib/xword1",
        None,
        "train",
        [{"instruction": "i", "input": "### Instruction: x ### Clue: Feline pet (3)", "output": "CAT"}],
    )
    (x,) = load_source("xword")
    assert x.question == XWORD_INSTRUCTION + "\n\nFeline pet (3)"
    assert (x.solution, x.cot_type) == ("CAT", "crossword")

    ids = ["1983-1", "2021-15", "2022-1", "2023-5", "2024-II-3"]
    hub.add(
        "qq8933/AIME_1983_2024",
        None,
        "train",
        [{"ID": i, "Question": f"q{i}", "Answer": "7", "Part": None} for i in ids],
    )
    assert [e.question for e in load_source("AIME")] == ["q1983-1", "q2021-15"]  # 1983–2021 (Table B.13)
    assert len(load_source("AIME", max_year=2022)) == 3  # the official add_aime.py cut-off

    rows = [{"input": f"### Clue: c{i} (3)", "output": "abc"} for i in range(1200)]
    hub.add("0xharib/xword1", None, "train", rows)
    picked = load_source("xword")
    assert len(picked) == 1000  # DS_TO_SELECTION: take 1000
    assert [e.question for e in picked] == [e.question for e in load_source("xword")]  # seeded (42)
    assert len(load_source("xword", apply_selection=False)) == 1200


def test_gpqa_excludes_diamond_and_formats_choices(hub: FakeHub) -> None:
    def g(q: str) -> dict[str, Any]:
        return {
            "Question": q,
            "Correct Answer": f"right-{q}\n",
            "Incorrect Answer 1": "w1",
            "Incorrect Answer 2": "w2",
            "Incorrect Answer 3": "w3",
            "Explanation": "because",
            "High-level domain": "Physics",
        }

    hub.add("Idavidrein/gpqa", "gpqa_extended", "train", [g("Q1"), g("Q2"), g("Q3")])
    hub.add("Idavidrein/gpqa", "gpqa_diamond", "train", [g("Q2")])
    exs = load_source("GPQA")
    assert [e.metadata["raw_question"] for e in exs] == ["Q1", "Q3"]
    for e in exs:
        letter = e.metadata["answer_letter"]
        assert e.question.startswith(e.metadata["raw_question"] + "\nAnswer Choices:\n(A) ")
        assert f"({letter}) right-{e.metadata['raw_question']}\n" in e.question + "\n"
        assert e.solution == "because\n\nAnswer: " + letter
        assert e.cot_type == "science" and e.metadata["source_type"] == "Idavidrein/gpqa"
    assert [e.question for e in load_source("GPQA")] == [e.question for e in exs]  # reproducible
    raw = load_source("GPQA", format_choices=False)
    assert [e.question for e in raw] == ["Q1", "Q3"] and raw[0].solution == "because"


def test_scieval_cleaning_and_selection(hub: FakeHub) -> None:
    hub.add(
        "OpenDFM/SciEval",
        None,
        "test",
        [
            {
                "question": "Given ...\nOptimal solvent:\n\nAnswer:",
                "answer": ["CO"],
                "task_name": "reagent selection",
                "category": "chemistry",
                "type": "knowledge",
                "topic": None,
            },
            {
                "question": "No answer",
                "answer": None,
                "task_name": "SocraticQA",
                "category": "c",
                "type": "t",
            },
        ],
    )
    hub.add(
        "OpenDFM/SciEval",
        None,
        "validation",
        [
            {
                "question": "Why?\n\nA. x\n\nAnswer:",
                "answer": ["A"],
                "task_name": "MedQA",
                "category": "biology",
                "type": "knowledge",
                "topic": None,
            }
        ],
    )
    exs = load_source("SciEval", apply_selection=False)
    assert [e.question for e in exs] == ["Given ...\nWhat is the optimal solvent?", "Why?\n\nA. x"]
    assert exs[0].solution == "CO" and exs[0].cot_type == "science"
    assert exs[1].cot_type == "health science"
    assert exs[0].metadata["source_type"] == "OpenDFM/SciEval/chemistry/knowledge/reagent selection"
    # official select_examples_scieval may append a row twice; collect() deduplicates
    assert sorted({e.question for e in load_source("SciEval")}) == sorted(e.question for e in exs)
    assert len(list(collect(["SciEval"]))) == 2


def test_select_scieval_balances_tasks() -> None:
    from csia.s1.data.schema import S1Example

    exs = [
        S1Example(f"q{i}", "a", "SciEval", metadata={"task_name": t, "topic": None})
        for i, t in enumerate(["MedQA"] * 50 + ["PubMedQA"] * 50)
    ]
    picked = C.select_scieval(exs, n=10)
    assert {e.metadata["task_name"] for e in picked} == {"MedQA", "PubMedQA"}
    assert picked == C.select_scieval(exs, n=10)  # seed 42


def test_livecodebench_hard_and_cumulative_releases(hub: FakeHub) -> None:
    path = "livecodebench/code_generation_lite"
    hub.add(
        path,
        "release_v1",
        "test",
        [
            {"question_content": " A ", "difficulty": "hard", "platform": "atcoder"},
            {"question_content": "B", "difficulty": "easy", "platform": "leetcode"},
        ],
    )
    hub.add(path, "release_v2", "test", [{"question_content": "A", "difficulty": "hard"}])
    hub.add(path, "release_v3", "test", [{"question_content": "C", "difficulty": "hard"}])
    exs = list(collect(["LiveCodeBench"]))
    assert [(e.question, e.metadata["source_type"]) for e in exs] == [
        ("A", "LiveCodeBench/release_v1"),
        ("C", "LiveCodeBench/release_v3"),
    ]
    assert exs[0].solution is None and exs[0].cot_type == "coding"
    assert all(c[3].get("version_tag") for c in hub.calls)


# ------------------------------------------------------------------------- local files and errors
def test_s1_prob_and_teasers_from_local_files(hub: FakeHub, tmp_path: Path) -> None:
    prob = write_jsonl(tmp_path / "prob.jsonl", [{"question": " Let X ~ N(0,1). ", "solution": "proof"}])
    teasers = tmp_path / "teasers.json"
    teasers.write_text(
        json.dumps(
            [
                {"Question": "Hard one", "Answer": "42", "Difficulty": "Hard"},
                {"Question": "Easy one", "Answer": "1", "Difficulty": "Easy"},
            ]
        ),
        encoding="utf-8",
    )
    exs = list(collect(["s1-prob", "s1-teasers"], local_files={"s1-prob": prob, "s1-teasers": teasers}))
    assert [(e.source, e.question, e.solution) for e in exs] == [
        ("s1-prob", "Let X ~ N(0,1).", "proof"),
        ("s1-teasers", "Hard one", "42"),  # "We only take examples with the highest difficulty level"
    ]
    assert exs[1].metadata["source_type"] == "simplescaling/s1-teasers"
    assert hub.calls == []  # local files never touch the Hub

    hub.add("simplescaling/s1-teasers", None, "train", [{"Question": "Q", "Answer": "A"}])
    (t,) = load_source("s1-teasers")
    assert (t.question, t.solution) == ("Q", "A")


def test_local_file_with_subsets(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "agieval.jsonl",
        [
            {"_subset": "math_agieval", "_split": "test", "question": "hard", "solution": "s", "level": 5},
            {
                "_subset": "math_agieval",
                "_split": "dev",
                "question": "other split",
                "solution": "s",
                "level": 5,
            },
            {"_subset": "aqua_rat", "question": "AQ", "solution": "s"},
            {"passage": "P.", "question": "Q", "options": ["(A) 1"], "solution": "A"},  # -> first subset
        ],
    )
    exs = load_source("AGIEval", local_file=path)
    assert [e.metadata["source_type"] for e in exs] == [
        "baber/agieval/sat_en",
        "baber/agieval/aqua_rat",
        "baber/agieval/math_agieval",
    ]
    assert all("_subset" not in e.metadata and "_split" not in e.metadata for e in exs)


def test_unreachable_hub_suggests_local_files(hub: FakeHub) -> None:
    with pytest.raises(RuntimeError, match="local_files"):
        load_source("MATH")


def test_collect_dedup_and_max_per_source(hub: FakeHub) -> None:
    hub.add(
        "simplescaling/openaimath", None, "train", [{"problem": f"p{i}", "subject": "A"} for i in range(5)]
    )
    hub.add("KbsdJames/Omni-MATH", None, "test", [{"problem": "p0"}, {"problem": "o1"}, {"problem": "o2"}])
    exs = list(collect(["MATH", "OmniMath"], max_per_source=2))
    assert [(e.source, e.question) for e in exs] == [
        ("MATH", "p0"),
        ("MATH", "p1"),
        ("OmniMath", "o1"),
        ("OmniMath", "o2"),
    ]
    exs = list(collect(["OmniMath", "MATH"], dedup=False))
    assert len(exs) == 8 and C.count_by_source(exs) == {"OmniMath": 3, "MATH": 5}


# -------------------------------------------------------------------------------------- counts
def test_check_counts() -> None:
    exact = {n: s.expected_count for n, s in SOURCES.items()}
    assert check_counts(exact) == []
    off = dict(exact, MATH=11_000)
    issues = check_counts(off)
    assert any(i.startswith("MATH: measured 11,000 vs Table B.13 11,999") for i in issues)
    assert any(i.startswith("total:") for i in issues)
    assert check_counts(off, rel_tol=0.1) == []
    assert check_counts({"AIME": 890, "Foo": 3}) == ["Foo: not a Table B.13 source (measured 3)"]
    missing = check_counts({"AIME": 890}, require_all=True)
    assert len(missing) == 15 and all("missing" in m for m in missing)


# ---------------------------------------------------------------------------------- released data
def test_source_type_mapping() -> None:
    assert source_from_source_type("qfq/openaimath/Algebra") == "MATH"
    assert source_from_source_type("simplescaling/openaimath/Geometry") == "MATH"
    assert source_from_source_type("LiveCodeBench/release_v2") == "LiveCodeBench"
    assert source_from_source_type("qq8933/AIME_1983_2024") == "AIME"
    assert source_from_source_type("Idavidrein/gpqa") == "GPQA"
    assert source_from_source_type("qfq/stats_qual") == "s1-prob"
    assert source_from_source_type("baber/agieval/sat_math") == "AGIEval"
    assert source_from_source_type("unknown/thing") is None


def test_load_released_s1k(hub: FakeHub) -> None:
    hub.add(
        "simplescaling/s1K",
        None,
        "train",
        [
            {
                "question": "Q",
                "solution": "S",
                "cot_type": "math",
                "source_type": "qfq/openaimath/Algebra",
                "metadata": "{'level': 5, 'subject': 'Algebra'}",
                "cot": None,
                "thinking_trajectories": ["step 1", "step 2"],
                "attempt": "Answer: 3",
            }
        ],
    )
    (ex,) = load_released("s1K")
    assert ex.source == "MATH" and ex.question == "Q" and ex.solution == "S"
    assert ex.thinking == "step 1\nstep 2" and ex.attempt == "Answer: 3"
    assert ex.metadata["level"] == 5 and ex.metadata["source_type"] == "qfq/openaimath/Algebra"
    assert ex.metadata["teacher"] == "gemini" and ex.metadata["released_dataset"] == "simplescaling/s1K"


def test_load_released_s1k11_uses_r1_traces(hub: FakeHub) -> None:
    hub.add(
        "simplescaling/s1K-1.1",
        None,
        "train",
        [
            {
                "question": "Q",
                "solution": "S",
                "cot_type": "science",
                "source_type": "Idavidrein/gpqa",
                "metadata": "not a dict",
                "gemini_thinking_trajectory": "g-think",
                "gemini_attempt": "g",
                "deepseek_thinking_trajectory": "d-think",
                "deepseek_attempt": "d",
                "gemini_grade": "No",
                "gemini_grade_reason": "...",
                "deepseek_grade": "Yes",
                "deepseek_grade_reason": "...",
            }
        ],
    )
    (ex,) = load_released("s1K-1.1")
    assert (ex.thinking, ex.attempt, ex.teacher_correct) == ("d-think", "d", True)
    assert ex.metadata["teacher"] == "deepseek" and ex.metadata["raw_metadata"] == "not a dict"
    assert ex.source == "GPQA" and ex.cot_type == "science"
    (gem,) = load_released("simplescaling/s1K-1.1", teacher="gemini")
    assert (gem.thinking, gem.attempt, gem.teacher_correct) == ("g-think", "g", False)


def test_load_released_59k_features_from_local_file(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "59k.jsonl",
        [
            {
                "question": "Q",
                "solution": None,
                "cot_type": "coding",
                "source_type": "LiveCodeBench/release_v1",
                "metadata": "{}",
                "thinking_trajectories": ["t"],
                "attempt": "a",
                "isqwen7bcorrect": False,
                "isqwen32bcorrect": True,
                "isgeminicorrect": True,
                "gemini_length": 5601,
                "domain": "Combinatorics",
                "extra_col": 1,
            }
        ],
    )
    (ex,) = load_released("59K", path=path)
    assert ex.model_correct == {C.QWEN_7B: False, C.QWEN_32B: True}
    assert ex.teacher_correct is True and ex.thinking_length == 5601
    assert ex.domain == "05"  # MSC title -> code (data/msc.json)
    assert ex.metadata["extra_columns"] == {"extra_col": 1}
    assert ex.metadata["released_dataset"] == "simplescaling/data_ablation_full59K"


def test_load_released_errors_list_columns(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "bad.jsonl", [{"question": "Q", "text": "tokenized"}])
    with pytest.raises(KeyError, match=r"columns found: \['question', 'text'\]"):
        load_released("s1K", path=path)
    (ex,) = load_released("s1K", path=path, require_trace=False)
    assert ex.thinking is None and ex.source == "unknown"
    with pytest.raises(KeyError, match="expected one of"):
        load_released("s2K")
