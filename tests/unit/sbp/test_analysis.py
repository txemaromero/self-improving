"""SBP analysis (§3.5.2, §3.6, App. B.1.3, B.2): judge prompts, MockLLM judges, mideval gate, Table 3.3
quality metrics, random-pairs embedding statistics and latent-concept analysis."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import csia.sbp.analysis.judge_mock as jm
from csia.core.config.schema import LLMConfig
from csia.core.eval import load_references
from csia.core.llm import DEFAULT_REGISTRY, LLMClient, LLMRequest, regex_responder
from csia.core.text import near_duplicate_flags
from csia.sbp.analysis.concepts import (
    CONCEPT_DOMAINS,
    RELATIONS,
    ConceptConfig,
    analyze_concepts_sync,
    estimate_concepts_cost,
    frequency_table,
    parse_concept_answer,
    parse_relation,
)
from csia.sbp.analysis.judges import (
    JudgeSettings,
    Rate,
    parse_factuality,
    parse_verdict,
    run_judge,
    run_sync,
    sample_indices,
)
from csia.sbp.analysis.mideval import (
    MidevalConfig,
    MidevalFailed,
    calibrated_thresholds,
    estimate_mideval_cost,
    gate,
    run_mideval_sync,
)
from csia.sbp.analysis.prompts import (
    DESIGNED_PROMPTS,
    LITERAL_PROMPTS,
    fill_prompt,
    load_prompt,
    placeholders,
)
from csia.sbp.analysis.quality_metrics import (
    QualityConfig,
    compute_quality_sync,
    duplicate_stats,
    estimate_quality_cost,
)
from csia.sbp.analysis.random_pairs import (
    build_random_pairs,
    embedding_similarity_table,
    pair_cosines,
    random_pairs_like,
    similarity_report,
    similarity_stats,
)

ROOT = Path(__file__).resolve().parents[3]
VERIFICATION = ROOT / "docs" / "verification" / "sbp.md"
REFERENCES = ROOT / "src" / "csia" / "sbp" / "references.yaml"
FAST = JudgeSettings(bootstrap_resamples=200)


def client() -> LLMClient:
    return LLMClient(LLMConfig(retry_initial_s=0, retry_max_s=0, cache_dir=None))


# --------------------------------------------------------------------------- documents for the mock judges
TOPICS = {
    "coffee": [
        "coffee",
        "espresso",
        "cappuccino",
        "barista",
        "roast",
        "beans",
        "cafe",
        "latte",
        "grinder",
        "brewing",
    ],
    "eyes": [
        "eye",
        "swollen",
        "pain",
        "symptoms",
        "doctor",
        "allergy",
        "eyelid",
        "treatment",
        "infection",
        "vision",
    ],
    "trains": [
        "train",
        "railway",
        "station",
        "locomotive",
        "tracks",
        "commuter",
        "platform",
        "ticket",
        "schedule",
        "carriage",
    ],
    "chess": [
        "chess",
        "opening",
        "bishop",
        "knight",
        "endgame",
        "tournament",
        "pawn",
        "castling",
        "grandmaster",
        "rook",
    ],
    "garden": [
        "garden",
        "tomato",
        "soil",
        "compost",
        "seedling",
        "watering",
        "harvest",
        "weeds",
        "greenhouse",
        "mulch",
    ],
}
#: Stop words of the mock judges (no content), so documents on different topics share no content word.
FILLER = [
    "the",
    "and",
    "with",
    "from",
    "that",
    "this",
    "was",
    "were",
    "has",
    "had",
    "for",
    "are",
    "but",
    "not",
    "into",
    "over",
    "about",
    "some",
    "can",
    "will",
]
NAMES = {"coffee": "Lisbon", "eyes": "Boston", "trains": "Zurich", "chess": "Moscow", "garden": "Kyoto"}


def topic_doc(topic: str, seed: int, n_sentences: int = 6) -> str:
    """Random sentences on one topic (no repeated 8-word window), starting with the topic's name and with a
    capitalised place name inside every sentence."""
    rng = np.random.default_rng(seed)
    words = TOPICS[topic]
    sentences = []
    for i in range(n_sentences):
        body = [str(rng.choice(words)) if rng.random() < 0.5 else str(rng.choice(FILLER)) for _ in range(11)]
        body.insert(4, NAMES[topic])
        first = topic if i == 0 else str(rng.choice(words))
        sentences.append(f"{first.capitalize()} {' '.join(body)}.")
    return " ".join(sentences)


def repetitive(doc: str) -> str:
    loop = "This is the best thing ever and you will love it so much."
    return doc + " " + " ".join([loop] * 4)


# --------------------------------------------------------------------------- literal prompts
def _verification_block(heading: str) -> str:
    text = VERIFICATION.read_text(encoding="utf-8")
    start = text.index(heading)
    m = re.search(r"```\n(.*?)\n```", text[start:], re.DOTALL)
    assert m is not None
    return m.group(1)


def _words(text: str) -> list[str]:
    return text.replace("’", "'").split()


@pytest.mark.parametrize(
    ("name", "heading"),
    [
        ("concept_analysis_thesis.txt", "### D.1 "),
        ("factuality_thesis.txt", "### D.2 "),
    ],
)
def test_literal_prompts_match_verification_word_for_word(name: str, heading: str) -> None:
    assert _words(load_prompt(name)) == _words(_verification_block(heading))


def test_literal_prompts_keep_paragraphs_and_thesis_typos() -> None:
    concept = load_prompt("concept_analysis_thesis.txt")
    assert placeholders(concept) == {"real_document", "synthesized_document"}
    assert "LESS OR EQUAL TO 10 WORDS" in concept and "seeks for advice </doc1_summary>" in concept
    assert concept.count("\n\n") == 7
    fact = load_prompt("factuality_thesis.txt")
    assert placeholders(fact) == {"document"}
    assert "(e.g., express disapproval of a politician in social media)" in fact
    assert fact.endswith("provide your answer:\n{document}")
    assert fact.count("\n\n") == 8 and "document has well-defined factuality." in fact  # wrap undone


def test_designed_prompts_structure() -> None:
    first_lines = set()
    for name in DESIGNED_PROMPTS:
        text = load_prompt(name)
        first_lines.add(text.splitlines()[0])
        assert re.search(r"_v\d+\.txt$", name)
        assert text.splitlines()[-1].startswith("Verdict: <"), name
        assert placeholders(text) and not placeholders(text) - {
            "doc1",
            "doc2",
            "document",
            "concept",
            "doc1_summary",
            "doc2_summary",
        }
    assert len(first_lines) == len(DESIGNED_PROMPTS)
    assert set(LITERAL_PROMPTS).isdisjoint(DESIGNED_PROMPTS)
    assert "same topic, event, entity, person, place, or object" in load_prompt("pair_irrelevance_v1.txt")
    assert "except for some extra white spaces, line breaks, or punctuation" in load_prompt(
        "pair_copying_v1.txt"
    )


def test_fill_prompt_single_pass_and_missing_fields() -> None:
    tmpl = load_prompt("repetition_v1.txt")
    doc = "code: {document} and {x} stay {}"
    filled = fill_prompt(tmpl, document=doc)
    assert doc in filled and "{document}" not in filled.replace(doc, "")
    with pytest.raises(KeyError):
        fill_prompt(tmpl)


# --------------------------------------------------------------------------- parsers
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Reason: x.\nVerdict: RELEVANT", "RELEVANT"),
        ("Reason: x.\n**Verdict:** irrelevant.", "IRRELEVANT"),
        ("verdict : `Relevant`, because they share coffee", "RELEVANT"),
        ("Verdict: RELEVANT\nWait.\nVerdict: IRRELEVANT", "IRRELEVANT"),
        ("Verdict: <RELEVANT or IRRELEVANT>", None),
        ("The documents are relevant.", None),
        ("Verdict: maybe", None),
    ],
)
def test_parse_verdict_binary(text: str, expected: str | None) -> None:
    assert parse_verdict(text, ("RELEVANT", "IRRELEVANT")) == expected


def test_parse_verdict_longest_label_and_hyphens() -> None:
    assert parse_verdict("Verdict: Not repetitive", ("REPETITIVE", "NOT REPETITIVE")) == "NOT REPETITIVE"
    assert parse_verdict("Verdict: REPETITIVE", ("REPETITIVE", "NOT REPETITIVE")) == "REPETITIVE"
    labels = ("NEAR-DUPLICATE", "NOT NEAR-DUPLICATE")
    assert parse_verdict("Verdict: near duplicate", labels) == "NEAR-DUPLICATE"
    assert parse_verdict("Verdict: NOT_NEAR-DUPLICATE", labels) == "NOT NEAR-DUPLICATE"
    assert parse_verdict("Verdict: Scope relation", RELATIONS) == "Scope"
    assert parse_verdict("Verdict: health", CONCEPT_DOMAINS) == "Health"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<not well defined></not well defined>", "undefined"),
        ("<well defined>True</well defined>", "factual"),
        ("Answer: <well-defined> false </well-defined>", "non_factual"),
        (
            "<well defined>True</well defined> ... on reflection <not well defined></not well defined>",
            "undefined",
        ),
        ("It is factual.", None),
    ],
)
def test_parse_factuality(text: str, expected: str | None) -> None:
    assert parse_factuality(text) == expected


def test_parse_concept_answer_and_relation() -> None:
    ans = parse_concept_answer(
        "<doc1_summary> coffee shops in SD </doc1_summary>\n<concept_c>coffee +\nSan Diego</concept_c>\n"
        "<doc2_summary> SD vs NYC coffee </doc2_summary>"
    )
    assert ans is not None and ans.concept == "coffee + San Diego" and not ans.over_word_limit()
    assert parse_concept_answer("<doc1_summary>a</doc1_summary><concept_c></concept_c>") is None
    assert parse_relation("Relation: a vs b\nVerdict: Causal relation") == ("Causal", "a vs b")
    assert parse_relation("Verdict: Contrastive") == ("Contrastive", "")
    assert parse_relation("Relation: a vs b") is None


def test_rate_complement_and_sampling() -> None:
    r = Rate("repetition", 0.1, 0.05, 0.2, 100, 10, 3)
    c = r.complement("non_repetition")
    assert c.rate == pytest.approx(0.9) and (c.ci_low, c.ci_high) == pytest.approx((0.8, 0.95))
    assert c.n_positive == 90 and c.n_unparsed == 3
    assert sample_indices(10, None, 0) == list(range(10))
    s = sample_indices(100, 7, 3)
    assert s == sorted(s) and len(set(s)) == 7 and s == sample_indices(100, 7, 3)


# --------------------------------------------------------------------------- MockLLM judges
def test_mock_judges_answer_in_the_prompt_formats() -> None:
    a, b = topic_doc("coffee", 1), topic_doc("coffee", 2)
    other = topic_doc("chess", 3)
    s = FAST

    async def run() -> dict[str, list[Any]]:
        c = client()
        rel = await run_judge(
            c,
            "mideval_relevance_v1.txt",
            [{"doc1": a, "doc2": b}, {"doc1": a, "doc2": other}],
            lambda t: parse_verdict(t, ("RELEVANT", "IRRELEVANT")),
            s,
            tag="t",
        )
        nov = await run_judge(
            c,
            "mideval_novelty_v1.txt",
            [{"doc1": a, "doc2": b}, {"doc1": a, "doc2": a.replace(".", " .")}],
            lambda t: parse_verdict(t, ("NOVEL", "NEAR-DUPLICATE")),
            s,
            tag="t",
        )
        rep = await run_judge(
            c,
            "repetition_v1.txt",
            [{"document": a}, {"document": repetitive(a)}],
            lambda t: parse_verdict(t, ("REPETITIVE", "NOT REPETITIVE")),
            s,
            tag="t",
        )
        fac = await run_judge(
            c,
            "factuality_thesis.txt",
            [{"document": a}, {"document": "I think my day was fine and I slept well."}],
            parse_factuality,
            s,
            tag="t",
        )
        return {
            "rel": [o.value for o in rel],
            "nov": [o.value for o in nov],
            "rep": [o.value for o in rep],
            "fac": [o.value for o in fac],
        }

    out = run_sync(run())
    assert out["rel"] == ["RELEVANT", "IRRELEVANT"]
    assert out["nov"] == ["NOVEL", "NEAR-DUPLICATE"]
    assert out["rep"] == ["NOT REPETITIVE", "REPETITIVE"]
    assert out["fac"] == ["factual", "undefined"]


@pytest.fixture
def flaky_responder() -> Iterator[None]:
    """Answers garbage to the first sample of prompts containing a marker, a valid verdict afterwards."""

    def respond(req: LLMRequest, rng: Any) -> str:
        return "I cannot decide." if req.sample_index == 0 else "Reason: ok.\nVerdict: RELEVANT"

    DEFAULT_REGISTRY.register(regex_responder("test/flaky", r"FLAKY-MARKER", respond, priority=100))
    yield
    DEFAULT_REGISTRY.unregister("test/flaky")


@pytest.mark.usefixtures("flaky_responder")
def test_run_judge_resamples_unparsable_answers() -> None:
    c = client()
    items = [{"doc1": "FLAKY-MARKER one", "doc2": "two"}, {"doc1": topic_doc("coffee", 1), "doc2": "x"}]
    parse = lambda t: parse_verdict(t, ("RELEVANT", "IRRELEVANT"))  # noqa: E731
    out = run_sync(run_judge(c, "mideval_relevance_v1.txt", items, parse, FAST, tag="t"))
    assert out[0].value == "RELEVANT" and out[0].attempts == 2
    assert out[1].ok and out[1].attempts == 1
    never = run_sync(
        run_judge(
            c, "mideval_relevance_v1.txt", items[:1], lambda t: None, JudgeSettings(max_attempts=3), tag="t"
        )
    )
    assert never[0].value is None and never[0].attempts == 3


# --------------------------------------------------------------------------- mideval
def good_pairs(n: int) -> list[tuple[str, str]]:
    topics = list(TOPICS)
    return [(topic_doc(topics[i % 5], i), topic_doc(topics[i % 5], 100 + i)) for i in range(n)]


def bad_pairs(n: int) -> list[tuple[str, str]]:
    topics = list(TOPICS)
    out = []
    for i in range(n):
        d1 = topic_doc(topics[i % 5], i)
        out.append((d1, repetitive(d1)))
    return out


def test_mideval_gate_passes_on_good_and_fails_on_copied_repetitive_pairs() -> None:
    cfg = MidevalConfig(sample_size=8, judge=FAST)
    ok = run_mideval_sync(client(), good_pairs(20), cfg)
    assert ok.passed and ok.reasons == [] and ok.n_pairs == 8 and len(ok.sample_indices) == 8
    assert ok.metrics["pair_relevance"].rate == 1.0 and ok.metrics["non_repetition"].rate == 1.0
    ok.raise_if_failed()
    bad = run_mideval_sync(client(), bad_pairs(10), cfg)
    assert not bad.passed
    joined = " ".join(bad.reasons)
    assert "pair_novelty" in joined and "non_repetition" in joined and "pair_relevance" not in joined
    with pytest.raises(MidevalFailed):
        bad.raise_if_failed()
    assert "FAILED" in bad.summary() and bad.to_dict()["passed"] is False


def test_gate_rules_and_calibration() -> None:
    def rate(name: str, value: float | None, n: int = 10) -> Rate:
        return Rate(name, value, value, value, n if value is not None else 0, 0, 0)

    thr = MidevalConfig().thresholds()
    assert thr == {"pair_relevance": 0.5, "pair_novelty": 0.5, "non_repetition": 0.9}  # D-SBP-3
    metrics = {
        "pair_relevance": rate("r", 0.6),
        "pair_novelty": rate("n", 0.95),
        "non_repetition": rate("p", 0.9),
    }
    assert gate(metrics, thr, min_judged_fraction=0.5, n_items=10) == (True, [])
    metrics["non_repetition"] = rate("p", 0.89)
    passed, reasons = gate(metrics, thr, min_judged_fraction=0.5, n_items=10)
    assert not passed and reasons == ["non_repetition = 0.890 < threshold 0.900"]
    metrics["non_repetition"] = rate("p", None)
    assert "no parseable" in gate(metrics, thr, min_judged_fraction=0.5, n_items=10)[1][0]
    metrics["non_repetition"] = rate("p", 1.0, n=3)
    assert "only 3/10" in gate(metrics, thr, min_judged_fraction=0.5, n_items=10)[1][0]

    real = {
        "pair_relevance": rate("r", 0.45),
        "pair_novelty": rate("n", 1.0),
        "non_repetition": rate("p", 0.95),
    }
    cal = MidevalConfig(calibrate_on_real_pairs=True, calibration_margin=0.1)
    assert calibrated_thresholds(cal, real) == pytest.approx(
        {"pair_relevance": 0.35, "pair_novelty": 0.5, "non_repetition": 0.85}
    )
    assert calibrated_thresholds(MidevalConfig(), real) == thr


def test_mideval_reports_real_pairs_and_estimates_cost() -> None:
    cfg = MidevalConfig(sample_size=4, judge=FAST)
    res = run_mideval_sync(client(), good_pairs(6), cfg, real_pairs=good_pairs(5))
    assert res.reference is not None and res.reference["pair_relevance"].n == 4
    est = estimate_mideval_cost(good_pairs(6), cfg, model="mock-1", real_pairs=good_pairs(5))
    assert est.n_requests == 3 * 4 * 2 and est.usd == 0.0
    paid = estimate_mideval_cost(good_pairs(6), cfg, model="claude-haiku-5-5", expected_output_tokens=50)
    assert paid.n_requests == 12 and paid.output_tokens == 12 * 50 and paid.usd is not None and paid.usd > 0


# --------------------------------------------------------------------------- Table 3.3
def test_duplicate_at_1m_on_a_crafted_set() -> None:
    base = topic_doc("trains", 7, n_sentences=8)
    near = [base, base.replace("Zurich", "Porto", 1), base + " Extra closing words here."]
    distinct = [topic_doc(t, 50 + i, n_sentences=8) for i, t in enumerate(TOPICS)]
    texts = near + distinct
    stats = duplicate_stats(texts, threshold=0.6)
    assert stats.n_docs == 8 and stats.n_with_duplicate == 3
    assert stats.duplicate_fraction == pytest.approx(3 / 8) and stats.unique_fraction == pytest.approx(5 / 8)
    assert stats.n_clusters == 6 and stats.dedup_removed_fraction == pytest.approx(2 / 8)
    assert stats.n_with_duplicate == sum(near_duplicate_flags(texts, threshold=0.6))
    assert duplicate_stats([]).n_docs == 0


def test_compute_quality_table_3_3_with_mock_judges() -> None:
    real_docs = [topic_doc(t, i) for i in range(4) for t in TOPICS]
    synth = [topic_doc(t, 200 + i) for i in range(2) for t in TOPICS]
    synth += [repetitive(synth[0]), repetitive(synth[1])]
    synth += ["The Zorblax engine of Quuxville fliggered the Wumbo plinths in Brexoria."]
    synth += ["I really think my lunch was nice and I am happy with my day."]
    pairs = [(real_docs[i], synth[i]) for i in range(len(synth) - 2)]
    cfg = QualityConfig(
        repetition_samples=None,
        non_factual_samples=None,
        pair_samples=None,
        judge=FAST,
        duplicate_max_docs=None,
    )
    with jm.mock_knowledge(real_docs):
        res = compute_quality_sync(
            client(),
            cfg,
            synthetic_docs=synth,
            synthetic_pairs=pairs,
            real_docs=real_docs,
            synthetic_name="200b",
        )
    s, r = res.rows["200b"], res.rows["real"]
    assert s.repetition is not None and s.repetition.rate == pytest.approx(2 / len(synth))
    assert r.repetition is not None and r.repetition.rate == 0.0
    assert s.non_factual is not None and s.non_factual.n_positive == 1
    assert s.factuality is not None and sum(s.factuality.values()) == pytest.approx(1.0)
    assert s.factuality["undefined"] == pytest.approx(1 / len(synth))
    assert s.duplicate is not None and s.duplicate.n_with_duplicate == 4  # the two repeated docs + sources
    assert s.pair_irrelevance is not None and s.pair_copying is not None
    assert r.pair_irrelevance is None and r.pair_copying is None
    md = res.to_markdown()
    assert "n.a." in md and "Duplicate@1M" in md and "Factual error" in md
    report = res.to_report(load_references(REFERENCES), {"200b": "200b", "real": "real"}).to_markdown()
    assert "Table 3.3" in report and "15.1%" in report and "| real / Pair-copying |" not in report


def test_quality_cost_estimate_counts_requests() -> None:
    docs = [topic_doc("garden", i) for i in range(30)]
    pairs = list(zip(docs[:10], docs[10:20], strict=True))
    cfg = QualityConfig(repetition_samples=5, non_factual_samples=7, pair_samples=4)
    est = estimate_quality_cost(
        cfg, model="mock-1", synthetic_docs=docs, synthetic_pairs=pairs, real_docs=docs
    )
    assert est.n_requests == (5 + 7) * 2 + 4 * 2
    only_dup = QualityConfig(metrics=["duplicate_1m"])
    assert estimate_quality_cost(only_dup, model="mock-1", synthetic_docs=docs).n_requests == 0
    assert compute_quality_sync(None, only_dup, synthetic_docs=docs).rows["synthetic"].duplicate is not None


# --------------------------------------------------------------------------- random pairs (Table B.1)
class HashingEmbedder:
    """Bag of words hashed into ``dim`` buckets, L2-normalised (test stand-in for an embedder)."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def test_pair_cosines_and_stats() -> None:
    emb = HashingEmbedder()
    a, b = topic_doc("coffee", 1), topic_doc("chess", 2)
    cos = pair_cosines(emb, [(a, a), (a, b)])
    assert cos[0] == pytest.approx(1.0)
    va, vb = emb.embed([a, b])
    assert cos[1] == pytest.approx(float(va @ vb))
    st = similarity_stats("x", np.array([0.2, 0.4, 0.9]))
    assert st.mean == pytest.approx(0.5) and st.std == pytest.approx(np.std([0.2, 0.4, 0.9])) and st.n == 3


def test_random_pairs_builders_are_seeded_and_size_matched() -> None:
    docs = [topic_doc(t, i) for i in range(3) for t in TOPICS]
    rp = build_random_pairs(docs, 40, seed=1)
    assert len(rp) == 40 and all(x != y for x, y in rp) and rp == build_random_pairs(docs, 40, seed=1)
    real = good_pairs(12)
    like = random_pairs_like(real, docs, seed=2)
    assert len(like) == len(real) and [d1 for d1, _ in like] == [d1 for d1, _ in real]
    assert like == random_pairs_like(real, docs, seed=2) and like != random_pairs_like(real, docs, seed=3)


def test_embedding_similarity_table_orders_like_table_b1() -> None:
    emb = HashingEmbedder()
    paired = good_pairs(15)
    docs = [d for p in paired for d in p]
    table = embedding_similarity_table(
        emb,
        paired=paired,
        random=random_pairs_like(paired, docs, seed=0),
        generated_sbp=[
            (d1, topic_doc("coffee", 900 + i) if "coffee" in d1 else d2) for i, (d1, d2) in enumerate(paired)
        ],
        generated_random=build_random_pairs(docs, 15, seed=4),
    )
    assert list(table) == ["paired", "random", "generated_sbp", "generated_random"]
    assert table["paired"].mean > table["random"].mean
    md = similarity_report(table, load_references(REFERENCES)).to_markdown()
    assert "Paired docs: mean cosine" in md and "0.79" in md


# --------------------------------------------------------------------------- latent concepts
def test_concept_analysis_with_mock_judges() -> None:
    pairs = [(topic_doc("coffee", i), topic_doc("coffee", 50 + i)) for i in range(3)]
    pairs += [(topic_doc("eyes", i), topic_doc("eyes", 60 + i)) for i in range(3)]
    res = analyze_concepts_sync(client(), pairs, ConceptConfig(sample_size=None, judge=FAST))
    assert res.n_pairs == 6 and res.n_unparsed == 0
    rec = res.records[0]
    assert rec.answer is not None and " + " in rec.answer.concept
    assert {r.domain for r in res.records} <= set(CONCEPT_DOMAINS)
    domains = {row.category: row.count for row in res.domains}
    assert domains["Culture"] == 3 and domains["Health"] == 3
    assert sum(r.fraction for r in res.relations) == pytest.approx(1.0)
    md = res.to_markdown()
    assert "| Real document summary | Concepts | Synthesized document summary |" in md
    est = estimate_concepts_cost(pairs, ConceptConfig(sample_size=4), model="mock-1")
    assert est.n_requests == 4 * 4


def test_frequency_table() -> None:
    rows = frequency_table(["Health", None, "Culture", "Health", "Other"], CONCEPT_DOMAINS)
    assert [(r.category, r.count) for r in rows[:3]] == [("Health", 2), ("Culture", 1), ("Other", 1)]
    assert rows[0].fraction == pytest.approx(0.5) and sum(r.fraction for r in rows) == pytest.approx(1.0)
    assert len(rows) == len(CONCEPT_DOMAINS)
