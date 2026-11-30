from pathlib import Path

import numpy as np
import pytest

from csia.core.eval import (
    Measured,
    ReferenceValue,
    Report,
    bootstrap_ci,
    load_references,
    majority_vote,
    paired_bootstrap_diff,
    parse_aime_integer,
    parse_boxed,
    parse_final_choice,
    parse_multi_choice,
    parse_yes_no,
    random_valid_choice,
)
from csia.core.text import (
    NgramIndex,
    has_shared_shingle,
    has_shingle_repetition,
    near_duplicate_flags,
    ngram_overlap_fraction,
    ngrams,
    normalize,
    word_tokenize,
)


# ---------------------------------------------------------------- text
def test_normalize_matches_sbp_rule() -> None:
    assert normalize("Hello, World! 2024 — “quoted” it's") == "hello world quoted it s"


def test_ngrams_and_overlap() -> None:
    toks = ["a", "b", "c", "d"]
    assert ngrams(toks, 2) == [("a", "b"), ("b", "c"), ("c", "d")]
    assert ngrams(toks, 5) == []
    assert ngram_overlap_fraction(["a", "b", "x", "d"], toks, 2) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        ngrams(toks, 0)


def test_shared_shingle_rule_for_sbp_dedup() -> None:
    d1 = list(range(20))
    assert has_shared_shingle(d1, [99, *range(5, 18), 98], k=13)  # 13 consecutive tokens of d1 in d2
    assert not has_shared_shingle(d1, [99, *range(5, 17), 98], k=13)  # only 12
    assert not has_shared_shingle(list(range(5)), list(range(5)), k=13)  # too short to have a shingle


def test_shingle_repetition_filter() -> None:
    base = list(range(13))
    assert has_shingle_repetition([*base, 100, *base], k=13)
    assert not has_shingle_repetition(list(range(40)), k=13)


def test_ngram_decontamination_index() -> None:
    idx = NgramIndex(n=8)
    idx.add(word_tokenize("find the number of ordered pairs of integers such that x plus y equals ten"))
    clean = word_tokenize("compute the area of a triangle with sides three four and five units")
    dirty = word_tokenize("please find the number of ordered pairs of integers such that it works")
    assert not idx.is_contaminated(clean)
    assert idx.is_contaminated(dirty)


def test_minhash_near_duplicates() -> None:
    base = "the quick brown fox jumps over the lazy dog near the quiet river bank in the morning light"
    texts = [base, base + " today", "completely different text about language model pretraining data"]
    flags = near_duplicate_flags(texts, threshold=0.6)
    assert flags == [True, True, False]


# ---------------------------------------------------------------- parsers
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Thought process: ... Answer: C.", "C"),
        ("Answer: B.  \n", "B"),
        ("Answer: E.", None),
        ("Answer: C", None),
        ("Answer: C. Extra", None),
        ("", None),
    ],
)
def test_quality_final_choice_rule(text: str, expected: str | None) -> None:
    assert parse_final_choice(text) == expected


def test_multi_choice_parser() -> None:
    assert parse_multi_choice("reasoning... Answer: A, C") == frozenset({"A", "C"})
    assert parse_multi_choice("no marker here") is None
    assert parse_multi_choice("Answer: none") is None


def test_boxed_and_aime_parsers() -> None:
    assert parse_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert parse_boxed("no box") is None
    assert parse_aime_integer(r"The answer is \boxed{033}") == 33
    assert parse_aime_integer("final 1000") is None
    assert parse_aime_integer("we get 12 then 204") == 204


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Reasoning.\nYes", True), ("Because...\nNo.", False), ("Yes it is right\nmaybe", None), ("", None)],
)
def test_yes_no_parser(text: str, expected: bool | None) -> None:
    assert parse_yes_no(text) is expected


# ---------------------------------------------------------------- voting / bootstrap
def test_majority_vote_and_random_valid_choice() -> None:
    assert majority_vote(["A", "B", "A", None]) == "A"
    assert majority_vote([None, None]) is None
    tie = [majority_vote(["A", "B"], seed=s) for s in range(20)]
    assert set(tie) == {"A", "B"}  # ties broken at random, reproducibly per seed
    assert random_valid_choice([None, "C", None], seed=3) == "C"
    picks = {random_valid_choice(["A", "B", "C", None], seed=s) for s in range(50)}
    assert picks == {"A", "B", "C"}


def test_bootstrap_ci_covers_mean_and_is_reproducible() -> None:
    rng = np.random.default_rng(0)
    x = rng.binomial(1, 0.6, size=500).astype(float)
    ci = bootstrap_ci(x, n_resamples=2000, seed=1)
    assert ci.low < x.mean() < ci.high and ci.high - ci.low < 0.15
    assert bootstrap_ci(x, n_resamples=2000, seed=1) == ci
    custom = bootstrap_ci(x, stat=lambda a: float(np.median(a)), n_resamples=200)
    assert custom.estimate in (0.0, 1.0)


def test_paired_bootstrap_detects_difference() -> None:
    rng = np.random.default_rng(0)
    a = rng.binomial(1, 0.7, size=400).astype(float)
    b = np.where(rng.random(400) < 0.25, 0.0, a)  # b is a with some answers flipped to wrong
    ci = paired_bootstrap_diff(a, b, n_resamples=3000)
    assert ci.estimate > 0 and ci.low > 0
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1, 0], [1])


# ---------------------------------------------------------------- references / reports
def test_references_need_a_source(tmp_path: Path) -> None:
    p = tmp_path / "refs.yaml"
    p.write_text('acc: {value: 56.22, source: "§2.4.2", unit: "%"}\n', encoding="utf-8")
    refs = load_references(p)
    assert refs["acc"].value == 56.22 and refs["acc"].source == "§2.4.2"
    p.write_text("acc: {value: 1.0}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source"):
        load_references(p)


def test_report_keeps_measured_and_reference_apart() -> None:
    ref = ReferenceValue("acc", 56.22, "§2.4.2", "%")
    rep = Report("QuALITY")
    rep.add("EntiGraph CPT", Measured(41.5, "%", ci=(40.0, 43.0), n=4609), ref)
    rep.add("not run", None, ref)
    md = rep.to_markdown()
    assert "41.5%" in md and "56.22%" in md and "no medido" in md and "§2.4.2" in md
    with pytest.raises(TypeError):
        rep.add("bad", ref, None)  # type: ignore[arg-type]
