"""Closed-book QA protocol: prompt, stop strings, parser and random valid choice (§2.4.2, Ap. A.7.1)."""

from collections.abc import Sequence
from typing import Any

from csia.core.infer import Generator, Sample, SamplingParams
from csia.entigraph.data import make_fixture_corpus
from csia.entigraph.data.schema import Article, Question
from csia.entigraph.eval.closed_book_qa import (
    QAEvalConfig,
    answer_stop_strings,
    build_qa_prompt,
    evaluate_prompts,
    parse_stop,
)


class FakeGenerator(Generator):
    """Returns scripted stop strings per prompt (None = sample without a final answer)."""

    def __init__(self, script: dict[str, list[str | None]]) -> None:
        self.script = script
        self.tokenizer = None
        self.calls: list[SamplingParams] = []

    def generate(
        self, prompts: Sequence[Any], params: SamplingParams, *, logits_processors: Any = None
    ) -> list[list[Sample]]:
        self.calls.append(params)
        out = []
        for p in prompts:
            key = next(k for k in self.script if k in p)
            out.append(
                [Sample("reasoning", 3, "stop" if s else "length", s) for s in self.script[key][: params.n]]
            )
        return out


def q(uid: str, answer: str) -> Question:
    return Question(uid, f"What is {uid}?", ("w", "x", "y", "z"), answer)


def test_prompt_format() -> None:
    art = Article("The Book", "Doe, Jane", "1960", "text")
    prompt = build_qa_prompt(art, q("thing", "B"))
    assert prompt.count("## Example 6\n### Question\n") == 1
    assert prompt.endswith(
        '### Question\nIn the context of "The Book", written by Jane Doe in 1960, what is thing? There is only one '
        "correct choice.\n### Choices\nA. w\nB. x\nC. y\nD. z\n### Thought Process and Answer\nThought process:"
    )


def test_stop_strings_and_parser() -> None:
    assert answer_stop_strings("ABCD", multi=False) == (
        "Answer: A.\n",
        "Answer: B.\n",
        "Answer: C.\n",
        "Answer: D.\n",
    )
    assert len(answer_stop_strings("ABCD", multi=True)) == 4 + 12 + 24 + 24  # official all-permutations set
    assert parse_stop("Answer: C.\n") == frozenset("C") and parse_stop("Answer: DB.\n") == frozenset("BD")
    assert parse_stop(None) is None and parse_stop("garbage") is None


def test_random_valid_choice_not_majority_and_parse_errors() -> None:
    # 3 valid samples: two say "A", one says "C" (correct). Majority voting would always fail;
    # the thesis' random valid choice picks C for some seeds.
    script: dict[str, list[str | None]] = {"q1?": ["Answer: A.\n", "Answer: A.\n", "Answer: C.\n", None]}
    items = [(q("q1", "C"), "prompt about q1?")]
    outcomes = set()
    for seed in range(30):
        res = evaluate_prompts(
            FakeGenerator(script), items, QAEvalConfig(n_samples=4, seed=seed, bootstrap_resamples=100)
        )
        outcomes.add(res.questions[0].correct)
        assert res.parse_error_rate == 0.25 and res.questions[0].n_valid == 3
    assert outcomes == {True, False}


def test_question_without_valid_sample_counts_as_wrong() -> None:
    script: dict[str, list[str | None]] = {"q1?": [None, None], "q2?": ["Answer: B.\n", "Answer: B.\n"]}
    items = [(q("q1", "A"), "q1?"), (q("q2", "B"), "q2?")]
    res = evaluate_prompts(FakeGenerator(script), items, QAEvalConfig(n_samples=2, bootstrap_resamples=100))
    assert res.accuracy == 0.5 and res.no_valid_rate == 0.5 and res.questions[0].chosen is None


def test_multi_answer_needs_exact_set() -> None:
    script: dict[str, list[str | None]] = {"m1?": ["Answer: DB.\n"], "m2?": ["Answer: B.\n"]}
    items = [(q("m1", "BD"), "m1?"), (q("m2", "BD"), "m2?")]
    res = evaluate_prompts(
        FakeGenerator(script), items, QAEvalConfig(n_samples=1, bootstrap_resamples=100), multi=True
    )
    assert [r.correct for r in res.questions] == [True, False]


def test_sampling_parameters_follow_config() -> None:
    gen = FakeGenerator({"q1?": ["Answer: A.\n"] * 64})
    evaluate_prompts(gen, [(q("q1", "A"), "q1?")], QAEvalConfig(bootstrap_resamples=100))
    p = gen.calls[0]
    assert p.n == 64 and p.temperature == 0.1 and p.max_new_tokens == 300 and "Answer: A.\n" in p.stop


def test_fixture_corpus_prompts_are_well_formed() -> None:
    corpus = make_fixture_corpus(2, 2)
    for art, question in corpus.questions():
        assert build_qa_prompt(art, question).endswith("Thought process:")
