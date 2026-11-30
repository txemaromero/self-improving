"""Closed-book summarization (§2.4.3, Ap. A.7.2): sQuALITY parsing, judge pipeline and normalisation."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import csia.entigraph.eval.judge_mock  # noqa: F401  (registers the judge responders)
from csia.core.config.schema import LLMConfig
from csia.core.infer import Generator, HFGenerator, Sample, SamplingParams
from csia.core.llm import LLMClient, MockBackend, MockRegistry, Price, PriceTable, regex_responder
from csia.core.models import ModelConfig, build_causal_lm
from csia.entigraph.data import Article, make_fixture_corpus
from csia.entigraph.data.squality import (
    PLOT_QUESTION,
    download_squality,
    human_summaries,
    load_squality,
    match_stories_to_articles,
    parse_squality_records,
    title_key,
)
from csia.entigraph.eval.summarization import (
    FALLBACK_CHAT,
    ArticleScore,
    ClaimCounts,
    SummarizationConfig,
    aggregate,
    chat_prompt,
    estimate_judge_cost,
    fill_prompt,
    normalised_ratio,
    parse_claims,
    parse_json_array,
    parse_labels,
    run_summarization_eval,
)
from csia.entigraph.prompts import load_prompt

PROMPTS = ("summary_claims_v1.txt", "summary_truth_v1.txt", "summary_salience_v1.txt")


def judge_client(**kw: Any) -> LLMClient:
    return LLMClient(LLMConfig(retry_initial_s=0, retry_max_s=0, cache_dir=None), **kw)


# --------------------------------------------------------------------------- prompt files
@pytest.mark.parametrize("name", PROMPTS)
def test_judge_prompt_files_exist_and_load(name: str) -> None:
    text = load_prompt(name)
    assert "{title}" in text and "{author}" in text and "JSON array" in text
    assert ("{summary}" in text) == (name == PROMPTS[0])
    assert ("{article}" in text and "{claims}" in text) == (name != PROMPTS[0])


def test_salience_prompt_uses_thesis_definitions() -> None:
    text = load_prompt("summary_salience_v1.txt")
    assert "contributes to the main message" in text  # Ap. A.7.2
    assert "factual detail that does not aid understanding" in text  # Ap. A.7.2 ("factual details ...")


def test_fill_prompt_is_single_pass() -> None:
    t = 'A {title} B {summary} C [{"id": 1}] {unknown}'
    out = fill_prompt(t, title="T", summary="has {title} inside")
    assert out == 'A T B has {title} inside C [{"id": 1}] {unknown}'


# --------------------------------------------------------------------------- chat formatting
def test_chat_prompt_fallback_and_template(tiny_tokenizer: Any) -> None:
    assert getattr(tiny_tokenizer, "chat_template", None) is None
    assert chat_prompt(tiny_tokenizer, "Summarize it.") == FALLBACK_CHAT.format(prompt="Summarize it.")
    assert chat_prompt(tiny_tokenizer, "Hi") == "<|user|>\nHi\n<|assistant|>\n"
    tok = copy.deepcopy(tiny_tokenizer)
    tok.chat_template = (
        "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}[assistant]{% endif %}"
    )
    assert chat_prompt(tok, "Hi", system="Be brief.") == "[system]Be brief.\n[user]Hi\n[assistant]"


# --------------------------------------------------------------------------- parsing
def test_parse_json_array_robust() -> None:
    assert parse_json_array('Sure!\n```json\n["a", "b"]\n```\nDone.') == ["a", "b"]
    assert parse_json_array('Claims: ["x"] (end)') == ["x"]
    assert parse_json_array("no json here") is None
    assert parse_claims('[" a ", "", "b"]') == ["a", "b"]
    assert parse_claims("[1, 2]") is None


def test_parse_labels_by_id() -> None:
    text = '[{"id": 2, "verdict": "FALSE"}, {"id": 1, "verdict": "true"}, {"id": 9, "verdict": "true"}]'
    assert parse_labels(text, 3, "verdict", "true", "false") == [True, False, None]
    assert parse_labels("garbage", 2, "verdict", "true", "false") is None


# --------------------------------------------------------------------------- sQuALITY
def _record(pid: str, document: str, plot: Sequence[str], qtext: str = PLOT_QUESTION) -> dict[str, Any]:
    return {
        "metadata": {"passage_id": pid, "uid": f"uid-{pid}", "license": "Gutenberg"},
        "document": document,
        "questions": [
            {
                "question_text": qtext,
                "question_number": 1,
                "responses": [
                    {"worker_id": str(i), "uid": f"r{i}", "response_text": t} for i, t in enumerate(plot)
                ],
            },
            {
                "question_text": "Describe the setting of the story.",
                "question_number": 2,
                "responses": [{"worker_id": "0", "uid": "s0", "response_text": "Space."}],
            },
        ],
    }


SQ_RECORDS = [
    _record(
        "1001",
        "The Project Gutenberg eBook of Cosmic Yo-Yo\n\nProduced by Someone\n\nCOSMIC YO-YO\n\nBy ROSS ROCKLYNNE\n\nBob...",
        ["\nBob Parker sells asteroids.\n", "Second reference."],
    ),
    _record("1002", "CAPTAIN CHAOS\n \n By NELSON S. BOND\n\n The ship...", ["Chaos plot."]),
    _record("1003", "AN UNKNOWN TALE\n\nNobody indexed this one.", ["Unknown plot."]),
    _record("1004", "BREAD AND CIRCUSES\n\nThe crowd...", ["Bread plot."], qtext="What's the plot?"),
]
ARTICLES = [
    Article("Cosmic Yo-Yo", "Rocklynne, Ross", "1950", "Bob Parker sells asteroids."),
    Article("Captain Chaos", "Bond, Nelson S.", "1942", "..."),
    Article("Captain Chaos", "Morrissey, D. Allen", "1951", "..."),
    Article("Bread & Circuses", "Doe, Jane", "1955", "..."),
    Article("Not In SQuALITY", "Roe, Rick", "1960", "..."),
]


def test_parse_squality_records() -> None:
    stories = parse_squality_records(SQ_RECORDS, split="train")
    assert [s.passage_id for s in stories] == ["1001", "1002", "1003", "1004"]
    q = stories[0].question()
    assert q is not None and q.number == 1 and len(q.responses) == 2
    assert q.responses[1].text == "Second reference." and stories[0].split == "train"
    assert stories[3].question() is not None  # non-standard wording: falls back to question_number 1
    assert stories[0].question("Describe the setting of the story.") is not None


def test_title_key() -> None:
    assert title_key("COSMIC YO-YO") == title_key("Cosmic Yo-Yo") == "cosmicyoyo"
    assert title_key("Bread & Circuses") == title_key("BREAD AND CIRCUSES")
    assert title_key("Les Misérables") == "lesmiserables"


def test_match_and_human_summaries() -> None:
    stories = parse_squality_records(SQ_RECORDS)
    matched = match_stories_to_articles(stories, ARTICLES)
    assert {uid: s.passage_id for uid, s in matched.items()} == {
        ARTICLES[0].uid: "1001",
        ARTICLES[1].uid: "1002",  # title collision resolved by the author's surname in the header
        ARTICLES[3].uid: "1004",
    }
    hs = human_summaries(stories, ARTICLES)
    assert hs[ARTICLES[0].uid] == "Bob Parker sells asteroids."  # plot question, first reference, stripped
    assert human_summaries(stories, ARTICLES, reference_index=1)[ARTICLES[0].uid] == "Second reference."
    assert ARTICLES[4].uid not in hs and ARTICLES[2].uid not in hs


def test_load_squality_and_cached_download(tmp_path: Path) -> None:
    d = tmp_path / "v1-3_txt"
    d.mkdir()
    for split, recs in (("train", SQ_RECORDS[:2]), ("dev", SQ_RECORDS[2:3]), ("test", SQ_RECORDS[3:])):
        (d / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    assert download_squality(tmp_path) == d  # files present: no network access (blocked in tests)
    stories = load_squality(d)
    assert [s.split for s in stories] == ["train", "train", "dev", "test"]


# --------------------------------------------------------------------------- normalisation
def test_normalised_ratio_policies() -> None:
    assert normalised_ratio(3, 2) == 1.5
    assert normalised_ratio(3, 0, "skip") is None
    assert normalised_ratio(3, 0, "floor_one") == 3.0
    assert normalised_ratio(3, 0, "add_one") == 4.0
    assert normalised_ratio(1, 3, "add_one") == 0.5
    assert normalised_ratio(0, 0, "floor_one") == 0.0


def _score(
    uid: str, mf: int, ms: int, hf: int, hs: int, cfg: SummarizationConfig, fail: bool = False
) -> ArticleScore:
    return ArticleScore(
        uid,
        uid,
        "short",
        ClaimCounts(n_claims=mf + ms, n_false=mf, n_salient=ms),
        ClaimCounts(n_claims=hf + hs, n_false=hf, n_salient=hs),
        None if fail else normalised_ratio(mf, hf, cfg.zero_human_count),
        None if fail else normalised_ratio(ms, hs, cfg.zero_human_count),
        fail,
    )


def test_aggregate_mean_of_ratios_and_zero_counts() -> None:
    cfg = SummarizationConfig(lengths=["short"], bootstrap_resamples=200)
    scores = [
        _score("a", 2, 1, 0, 2, cfg),
        _score("b", 3, 4, 1, 4, cfg),
        _score("c", 9, 9, 9, 9, cfg, fail=True),
    ]
    r = aggregate(scores, cfg)["short"]
    assert r.false_claims.value == r.false_claims.mean_of_ratios == 3.0 and r.false_claims.n_articles == 1
    assert r.salient_claims.value == pytest.approx((0.5 + 1.0) / 2) and r.salient_claims.n_articles == 2
    assert r.false_claims.ratio_of_means == 5.0 and r.salient_claims.ratio_of_means == pytest.approx(5 / 6)
    assert r.n_judge_failures == 1 and r.n_articles == 3
    rom = aggregate(scores, cfg.model_copy(update={"aggregation": "ratio_of_means"}))["short"]
    assert rom.false_claims.value == 5.0
    floor = cfg.model_copy(update={"zero_human_count": "floor_one"})
    r2 = aggregate([_score("a", 2, 1, 0, 2, floor), _score("b", 3, 4, 1, 4, floor)], floor)["short"]
    assert r2.false_claims.value == pytest.approx((2.0 + 3.0) / 2) and r2.false_claims.n_articles == 2
    none = aggregate([_score("a", 1, 0, 0, 0, cfg)], cfg)["short"]
    assert math.isnan(none.false_claims.value) and none.false_claims.ci is None
    assert math.isnan(none.salient_claims.ratio_of_means)


# --------------------------------------------------------------------------- end to end
A1 = Article(
    "The Voyage",
    "Berg, Anna",
    "1950",
    "Anna Berg sailed from Port Elmira to Duskmoor. The voyage took nine days. "
    "Anna Berg found a copper lantern in Duskmoor.",
)
A2 = Article(
    "The Telescope",
    "Holm, Lars",
    "1955",
    "Lars Holm built a glass telescope in Kestrel Bay. Lars Holm watched the stars.",
)
HUMAN = {
    A1.uid: "Anna Berg sailed from Port Elmira to Duskmoor. Anna Berg found a copper lantern in Duskmoor.",
    A2.uid: "Lars Holm built a glass telescope in Kestrel Bay. Lars Holm owned a purple dragon.",
}
MODEL = {
    (A1.title, "short"): "Anna Berg sailed from Port Elmira to Duskmoor. The voyage took nine days. "
    "Zork Quibble invented a flying submarine.",
    (
        A1.title,
        "long",
    ): "Anna Berg sailed from Port Elmira to Duskmoor. Anna Berg found a copper lantern in Duskmoor. "
    "Zork Quibble invented a flying submarine. Blorp Zane ate the moon.",
    (A2.title, "short"): "Lars Holm built a glass telescope in Kestrel Bay. Lars Holm owned a purple dragon. "
    "Lars Holm owned a green unicorn.",
    (A2.title, "long"): "Lars Holm built a glass telescope in Kestrel Bay.",
}


class ScriptedSummarizer(Generator):
    def __init__(self) -> None:
        self.tokenizer = None
        self.prompts: list[str] = []

    def generate(
        self, prompts: Sequence[Any], params: SamplingParams, *, logits_processors: Any = None
    ) -> list[list[Sample]]:
        out = []
        for p in prompts:
            self.prompts.append(p)
            length = "long" if "extremely long" in p else "short"
            title = next(t for t, _ in MODEL if f"“{t}”" in p)
            out.append([Sample(MODEL[(title, length)], 10, "eos")])
        return out


def test_end_to_end_counts_and_normalisation(tmp_path: Path, tiny_tokenizer: Any) -> None:
    gen = ScriptedSummarizer()
    cfg = SummarizationConfig(bootstrap_resamples=200)
    others = [Article("No Human", "X, Y", "1999", "text")]
    res = run_summarization_eval(gen, tiny_tokenizer, [A1, A2, *others], HUMAN, judge_client(), cfg, tmp_path)
    assert res.n_articles == 2 and res.n_without_human == 1
    # Table A.1 prompts in the fallback chat format.
    assert (
        gen.prompts[0] == "<|user|>\nSummarize the article “The Voyage” by Anna Berg for me.\n<|assistant|>\n"
    )
    assert (
        "Write an extremely long and detailed article regarding the book “The Voyage” by Anna Berg."
        in gen.prompts[1]
    )
    counts = {
        (s.uid, s.length): (s.model.n_false, s.model.n_salient, s.human.n_false, s.human.n_salient)
        for s in res.articles
    }
    assert counts == {
        (A1.uid, "short"): (1, 1, 0, 2),
        (A1.uid, "long"): (2, 2, 0, 2),
        (A2.uid, "short"): (2, 1, 1, 1),
        (A2.uid, "long"): (0, 1, 1, 1),
    }
    short, long = res.by_length["short"], res.by_length["long"]
    assert short.false_claims.value == 2.0 and short.false_claims.n_articles == 1  # A1 skipped: 0 human false
    assert short.salient_claims.value == pytest.approx(0.75)
    assert short.false_claims.ratio_of_means == 3.0 and short.salient_claims.ratio_of_means == pytest.approx(
        2 / 3
    )
    assert long.false_claims.value == 0.0 and long.salient_claims.value == 1.0
    judged = [
        json.loads(line) for line in (tmp_path / "judgements.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(judged) == 2 * 3 and {j["source"] for j in judged} == {"human", "short", "long"}
    a1_short = next(j for j in judged if j["uid"] == A1.uid and j["source"] == "short")
    assert a1_short["verdicts"] == [True, True, False] and a1_short["salience"] == [True, False, None]
    metrics = json.loads((tmp_path / "summary_metrics.json").read_text(encoding="utf-8"))
    assert metrics["by_length"]["short"]["false_claims"]["value"] == 2.0
    assert (tmp_path / "summaries.jsonl").exists() and (tmp_path / "article_scores.jsonl").exists()
    assert res.judge_usage["requests"] == 6 + 6 + 6  # claims, truth, salience for 6 summaries


def test_judge_parse_failures_are_retried_and_excluded(tmp_path: Path, tiny_tokenizer: Any) -> None:
    reg = MockRegistry()
    reg.register(
        regex_responder("bad-claims", r"^You will break a summary", lambda r, g: "I cannot do that.")
    )
    backend = MockBackend(reg)
    cfg = SummarizationConfig(lengths=["short"], parse_retries=1, bootstrap_resamples=100)
    res = run_summarization_eval(
        ScriptedSummarizer(), tiny_tokenizer, [A1], HUMAN, judge_client(backend=backend), cfg, tmp_path
    )
    assert backend.calls_by_responder["bad-claims"] == 2 * 2  # 2 summaries x (1 try + 1 retry)
    assert all(not j.claims_parsed for j in res.judgements)
    assert res.by_length["short"].n_judge_failures == 1 and math.isnan(
        res.by_length["short"].false_claims.value
    )


def test_empty_summary_has_zero_claims(tmp_path: Path, tiny_tokenizer: Any) -> None:
    class Silent(ScriptedSummarizer):
        def generate(
            self, prompts: Sequence[Any], params: SamplingParams, *, logits_processors: Any = None
        ) -> Any:
            return [[Sample("   ", 0, "eos")] for _ in prompts]

    cfg = SummarizationConfig(lengths=["short"], bootstrap_resamples=100)
    res = run_summarization_eval(Silent(), tiny_tokenizer, [A1], HUMAN, judge_client(), cfg, tmp_path)
    s = res.articles[0]
    assert s.model.n_claims == 0 and not s.judge_failure and s.salient_ratio == 0.0 and s.false_ratio is None


def test_run_with_tiny_model(tmp_path: Path, tiny_tokenizer: Any) -> None:
    model = build_causal_lm(
        ModelConfig(
            arch="gpt2", vocab_size=len(tiny_tokenizer), d_model=32, n_layers=1, n_heads=2, max_seq_len=256
        ),
        eos_token_id=tiny_tokenizer.eos_token_id,
        pad_token_id=tiny_tokenizer.pad_token_id,
    )
    gen = HFGenerator(model, tiny_tokenizer, batch_size=4)
    arts = make_fixture_corpus(2, 1, seed=0).articles
    human = {a.uid: a.text.split("\n\n")[0] for a in arts}
    cfg = SummarizationConfig(max_new_tokens=8, temperature=0.7, bootstrap_resamples=100)
    res = run_summarization_eval(gen, tiny_tokenizer, arts, human, judge_client(), cfg, tmp_path)
    assert res.n_articles == 2 and len(res.articles) == 4 and len(res.judgements) == 6
    rows = (tmp_path / "summaries.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 4 and {json.loads(r)["length"] for r in rows} == {"short", "long"}


# --------------------------------------------------------------------------- cost estimate
def test_estimate_judge_cost() -> None:
    cfg = SummarizationConfig()
    est = estimate_judge_cost([A1, A2, Article("No Human", "X", "1", "t")], HUMAN, cfg, model="gpt-4-turbo")
    assert est.n_requests == 2 * 3 * 3 and est.input_tokens > 0 and est.output_tokens > 0 and est.usd is None
    priced = estimate_judge_cost(
        [A1, A2], HUMAN, cfg, model="gpt-4-turbo", prices=PriceTable({"gpt-4-turbo": Price(10.0, 30.0)})
    )
    assert priced.usd is not None and priced.usd > 0
    short_only = estimate_judge_cost([A1], HUMAN, cfg.model_copy(update={"lengths": ["short"]}), model="m")
    assert short_only.n_requests == 2 * 3
