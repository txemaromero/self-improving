"""Literal prompts (word for word against the thesis, tests/fixtures/thesis_prompts.md) and corpus loaders."""

import json
import re
from pathlib import Path

import pytest

from csia.entigraph.data import (
    Corpus,
    load_generic_corpus,
    make_fixture_corpus,
    parse_coursera_records,
    parse_quality_records,
)
from csia.entigraph.data.coursera import parse_instruction
from csia.entigraph.synth import prompts as P

ROOT = Path(__file__).resolve().parents[3]


def annex_blocks() -> list[str]:
    """The thesis' literal prompts, in order: Ap. A.6.1 (×3), A.6.2, A.3, A.7.1 and B.4.4."""
    text = (ROOT / "tests" / "fixtures" / "thesis_prompts.md").read_text(encoding="utf-8")
    return re.findall(r"```text\n(.*?)```", text, flags=re.DOTALL)


def words(s: str) -> list[str]:
    s = s.replace("’", "'").replace("[EASY]", "").replace("[MEDIUM]", "").replace("[HARD]", "")
    return s.split()


def test_prompts_match_thesis_wording_word_for_word() -> None:
    blocks = annex_blocks()
    a1, a2, a3, a4, a5, a6 = blocks[:6]
    assert words(P.ENTITY_EXTRACTION_SYSTEM) == words(a1)
    assert words(P.TWO_ENTITY_RELATION_SYSTEM) == words(a2)
    assert words(P.THREE_ENTITY_RELATION_SYSTEM) == words(a3)
    assert words(
        " ".join([P.REPHRASE_EASY_SYSTEM, P.REPHRASE_MEDIUM_SYSTEM, P.REPHRASE_HARD_SYSTEM])
    ) == words(a4)
    assert words(P.QA_SFT_SYSTEM) == words(a5)
    assert words(P.QUALITY_FEW_SHOT_COT_PROMPT) == words(a6)


def test_prompt_typography_follows_official_code() -> None:
    # DECISIONS D-EG-4: interaction header on one line, ASCII apostrophes, the double space kept.
    assert "### Discussion of Interaction between <entity1> and <entity2> in context of <title>\n" in (
        P.TWO_ENTITY_RELATION_SYSTEM
    )
    assert "’" not in P.ENTITY_EXTRACTION_SYSTEM + P.QUALITY_FEW_SHOT_COT_PROMPT
    assert '"summary":  "<A concise summary of the article>"' in P.ENTITY_EXTRACTION_SYSTEM
    assert "\nChoices:\nA. Montague and Capulet" in P.QUALITY_FEW_SHOT_COT_PROMPT  # Example 3 quirk kept
    assert P.QUALITY_FEW_SHOT_COT_PROMPT.endswith("## Example 6\n")


def test_summary_prompts() -> None:
    assert P.summary_prompt("X", "Ann Lee") == "Summarize the article “X” by Ann Lee for me."
    assert P.summary_prompt("X", "Ann Lee", "long").startswith("Write an extremely long and detailed article")


def test_relation_user_message() -> None:
    msg = P.relation_user_message("DOC", ["a", "b", "c"])
    assert msg == "### Document Content:\nDOC\n### Entities:\n- a\n- b\n- c\n"


# ---------------------------------------------------------------- loaders
def test_fixture_is_deterministic_and_well_formed() -> None:
    a, b = make_fixture_corpus(4, 3, seed=1), make_fixture_corpus(4, 3, seed=1)
    assert [x.to_json() for x in a] == [x.to_json() for x in b]
    for art in a:
        assert len(art.questions) == 3
        for q in art.questions:
            assert len(q.options) == 4 and q.answer in "ABCD"
            correct = q.options["ABCD".index(q.answer)]
            assert correct in art.text  # the answer is stated in the article
    assert make_fixture_corpus(4, 3, seed=2).articles[0].text != a.articles[0].text


def test_quality_parsing_dedups_merges_and_sorts() -> None:
    rec = {
        "title": "B Story",
        "author": "Doe, Jane",
        "year": "1950",
        "topic": "t",
        "article": "Text.",
        "questions": [
            {"question": "Zeta?", "options": ["a", "b", "c", "d"], "gold_label": 3, "difficult": 1}
        ],
    }
    dup = {
        **rec,
        "questions": [
            {"question": "Alpha?", "options": ["a", "b", "c", "d"], "gold_label": 1, "difficult": 0}
        ],
    }
    other = {**rec, "title": "A Story", "questions": []}
    arts = parse_quality_records([rec, dup, other])
    assert [a.title for a in arts] == ["A Story", "B Story"]
    b = arts[1]
    assert [q.statement for q in b.questions] == ["Alpha?", "Zeta?"] and [q.answer for q in b.questions] == [
        "A",
        "C",
    ]
    assert b.questions[1].difficult and b.uid == "B Story by Doe, Jane"
    assert b.context_prefix == 'In the context of "B Story", written by Jane Doe in 1950,'
    assert b.contextualized(b.questions[0]).endswith("alpha? There is only one correct choice.")
    assert b.content.startswith('"B Story", Jane Doe, 1950.\n Text.')


def test_coursera_parsing() -> None:
    stmt, opts = parse_instruction("Question 2. Which are prime?\nA. 2\nB. 4\nC. 5\nD. 9")
    assert stmt == "Which are prime?" and opts == ("2", "4", "5", "9")
    corpus = parse_coursera_records(
        [
            {
                "input": "Lecture One\nBody text.",
                "source": "coursera",
                "instructions": ["Question 1. Which are prime?\nA. 2\nB. 4\nC. 5\nD. 9"],
                "outputs": ["CA"],
                "evaluation": "exam",
            }
        ]
    )
    a = corpus.articles[0]
    assert a.title == "Lecture One" and a.questions[0].answer == "AC"


def test_generic_corpus(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# My Title\nSome body.", encoding="utf-8")
    (tmp_path / "docs" / "b.txt").write_text("Plain body.", encoding="utf-8")
    c = load_generic_corpus(tmp_path / "docs", default_author="Me", default_year="2025")
    assert [a.title for a in c] == ["My Title", "b"] and c.articles[0].text == "Some body."
    jl = tmp_path / "c.jsonl"
    jl.write_text(
        json.dumps(
            {
                "title": "T",
                "author": "A",
                "year": 1999,
                "text": "X",
                "questions": [{"statement": "Q?", "options": ["a", "b"], "answer": "B"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    c2 = load_generic_corpus(jl)
    assert c2.articles[0].year == "1999" and c2.articles[0].questions[0].answer == "B"
    with pytest.raises(ValueError):
        load_generic_corpus(tmp_path / "missing.csv")


def test_validation_split_is_seeded_and_disjoint(tmp_path: Path) -> None:
    c = make_fixture_corpus(5, 4)
    val, test = c.split_questions(0.2, seed=0)
    assert val.isdisjoint(test) and len(val) == 4 and len(val | test) == 20
    assert c.split_questions(0.2, seed=0) == (val, test) and c.split_questions(0.2, seed=1) != (val, test)
    c.save(tmp_path / "c.jsonl")
    again = Corpus.load(tmp_path / "c.jsonl")
    assert [a.to_json() for a in again] == [a.to_json() for a in c]
