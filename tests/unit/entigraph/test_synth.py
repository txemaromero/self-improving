"""EntiGraph generation, robust parsing, budgets and resumption (unit tests)."""

from math import comb
from pathlib import Path

import pytest

import csia.entigraph.mock  # noqa: F401 - registers the EntiGraph responders
from csia.core.config import LLMConfig
from csia.core.data import read_sharded_jsonl
from csia.core.llm import (
    DEFAULT_REGISTRY,
    BudgetGuard,
    LLMClient,
    MockBackend,
    MockRegistry,
    Price,
    PriceTable,
    ResponseCache,
    regex_responder,
)
from csia.entigraph.data import make_fixture_corpus
from csia.entigraph.synth import (
    EntiGraphGenerator,
    EntiGraphSynthConfig,
    RepeatedSynthConfig,
    estimate_entigraph_cost,
    extract_json_object,
    parse_entities,
    qa_sft_synthesizer,
    rephrase_synthesizer,
)

FAST = {"retry_initial_s": 0.0, "retry_max_s": 0.0}


def client(tmp_path: Path, registry: MockRegistry | None = None) -> LLMClient:
    return LLMClient(
        LLMConfig(**FAST), backend=MockBackend(registry), cache=ResponseCache(tmp_path / "c.sqlite")
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"summary": "s", "entities": ["A", "B"]}',
        'Sure! ```json\n{"summary": "s", "entities": ["A", "B"]}\n``` done',
        "{“summary”: “s”, “entities”: [“A”, “B”]}",
        '{"summary": "s", "entities": ["A", "B",],}',
        "{'summary': 's', 'entities': ['A', 'B']}",
        'prefix {"note": "{not json"} then {"summary": "s", "entities": ["A", "a", " B "]}',
    ],
)
def test_entity_json_parsing_is_robust(text: str) -> None:
    assert parse_entities(text) == ("s", ["A", "B"])


@pytest.mark.parametrize(
    "text", ['{"summary": "s", "entities": [', "no json", '{"entities": []}', '{"entities": "A"}']
)
def test_entity_json_parsing_rejects_garbage(text: str) -> None:
    assert parse_entities(text) is None


def test_extract_json_object_nested() -> None:
    assert extract_json_object('x {"a": {"b": "}"}} y') == {"a": {"b": "}"}}


def test_pairs_triplets_budget_and_records(tmp_path: Path) -> None:
    corpus = make_fixture_corpus(3, 2)
    cfg = EntiGraphSynthConfig(max_entities=5, tokens_per_doc=2500)
    res = EntiGraphGenerator(client(tmp_path), cfg, tmp_path / "eg").run(corpus)
    recs = list(read_sharded_jsonl(res.corpus_dir))
    for d in res.docs:
        assert d.n_entities == 5 and d.n_pairs == comb(5, 2)  # ALL pairs
        assert 0 <= d.n_triplets <= comb(5, 3)
        # triplets stop once the per-document budget is reached
        if d.n_triplets:
            assert d.synthetic_tokens >= 2500 or d.n_triplets == comb(5, 3)
    kinds = {r["kind"] for r in recs}
    assert kinds <= {"pair", "triplet"} and "summary" not in kinds  # DECISIONS D-EG-2
    assert all(len(r["entities"]) == (2 if r["kind"] == "pair" else 3) for r in recs)
    assert res.n_texts == len(recs) and (tmp_path / "eg" / "doc_stats.jsonl").exists()


def test_summary_can_be_included(tmp_path: Path) -> None:
    corpus = make_fixture_corpus(1, 1)
    res = EntiGraphGenerator(
        client(tmp_path),
        EntiGraphSynthConfig(max_entities=3, include_summary=True, triplets=False),
        tmp_path / "eg",
    ).run(corpus)
    assert [r["kind"] for r in read_sharded_jsonl(res.corpus_dir)].count("summary") == 1


def test_resume_makes_no_new_calls(tmp_path: Path) -> None:
    corpus = make_fixture_corpus(2, 1)
    cfg = EntiGraphSynthConfig(max_entities=4, max_triplets_per_doc=2)
    c1 = client(tmp_path)
    first = EntiGraphGenerator(c1, cfg, tmp_path / "eg").run(corpus)
    c2 = client(tmp_path / "other-cache")  # fresh cache: only the ledger can avoid the calls
    second = EntiGraphGenerator(c2, cfg, tmp_path / "eg").run(corpus)
    assert c2.backend.calls == 0  # type: ignore[attr-defined]
    assert first.n_texts == second.n_texts


def test_entity_extraction_resamples_until_parseable(tmp_path: Path) -> None:
    reg = MockRegistry()
    for r in DEFAULT_REGISTRY._responders.values():  # copy the EntiGraph responders
        reg.register(r)
    reg.register(
        regex_responder(
            "broken-first",
            r"^As a knowledge analyzer, your task",
            lambda req, rng: (
                "not json at all" if req.sample_index < 2 else '{"summary": "s", "entities": ["X", "Y"]}'
            ),
            where="system",
            priority=10,
        )
    )
    gen = EntiGraphGenerator(client(tmp_path, reg), EntiGraphSynthConfig(triplets=False), tmp_path / "eg")
    res = gen.run(make_fixture_corpus(1, 1))
    assert res.docs[0].n_entities == 2 and res.docs[0].n_pairs == 1


def test_failed_extraction_is_reported(tmp_path: Path) -> None:
    reg = MockRegistry()
    reg.register(regex_responder("never", r".", lambda r, g: "nope", priority=10))
    res = EntiGraphGenerator(
        client(tmp_path, reg), EntiGraphSynthConfig(entity_attempts=2), tmp_path / "eg"
    ).run(make_fixture_corpus(1, 1))
    assert res.docs[0].failed and res.n_texts == 0


def test_budget_exhaustion_is_graceful(tmp_path: Path) -> None:
    prices = PriceTable({"mock": Price(1_000_000.0, 1_000_000.0)})
    c = LLMClient(
        LLMConfig(**FAST, max_concurrency=1),
        backend=MockBackend(),
        budget=BudgetGuard(prices, budget_usd=4000.0),
    )
    res = EntiGraphGenerator(
        c, EntiGraphSynthConfig(max_entities=5, max_tokens_relations=200), tmp_path / "eg"
    ).run(make_fixture_corpus(2, 1))
    assert res.budget_exhausted


def test_cost_estimate_scales_with_entities(tmp_path: Path) -> None:
    corpus = make_fixture_corpus(2, 1)
    prices = PriceTable({"mock": Price(1.0, 1.0)})
    c = LLMClient(LLMConfig(**FAST), backend=MockBackend(), prices=prices)
    small = estimate_entigraph_cost(corpus, c, EntiGraphSynthConfig(max_entities=4, triplets=False))
    big = estimate_entigraph_cost(corpus, c, EntiGraphSynthConfig(max_entities=8, triplets=False))
    assert small.n_requests == 2 * (1 + comb(4, 2)) and big.n_requests == 2 * (1 + comb(8, 2))
    assert big.usd is not None and small.usd is not None and big.usd > small.usd


def test_rephrase_and_qa_budgets(tmp_path: Path) -> None:
    corpus = make_fixture_corpus(2, 1)
    c = client(tmp_path)
    r = rephrase_synthesizer(c, RepeatedSynthConfig(total_tokens=1500), tmp_path / "r").run(corpus)
    styles = {rec["kind"] for rec in read_sharded_jsonl(r.corpus_dir)}
    assert styles <= {"easy", "medium", "hard"} and r.synthetic_tokens >= 1500 > r.synthetic_tokens - 400
    q = qa_sft_synthesizer(c, RepeatedSynthConfig(total_tokens=600, styles=["qa"]), tmp_path / "q").run(
        corpus
    )
    assert all("Question:" in rec["text"] for rec in read_sharded_jsonl(q.corpus_dir))
    with pytest.raises(ValueError):
        rephrase_synthesizer(c, RepeatedSynthConfig(styles=["weird"]), tmp_path / "x")
