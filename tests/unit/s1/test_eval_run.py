"""Budget-setting evaluation, majority-vote curve (Fig. 4.5b) and paired bootstrap (Table B.11)."""

from collections.abc import Sequence
from typing import Any

from csia.core.infer import Generator, Sample, SamplingParams
from csia.s1.data.schema import EvalItem
from csia.s1.eval.run import (
    BudgetSetting,
    MajorityConfig,
    evaluate_setting,
    majority_curve,
    paired_difference,
)
from csia.s1.infer.budget_forcing import BudgetForcingConfig
from csia.s1.prompts import IM_START


class Tok:
    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [1] * len(text.split())}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return " ".join("w" for _ in ids)


class Fake(Generator):
    """Thinks 3 words, answers with the question number; with n>1 returns n answers cycling over `pool`."""

    def __init__(self, pool: Sequence[str] = ("7",)) -> None:
        self.tokenizer = Tok()
        self.pool = list(pool)

    def generate(
        self, prompts: Sequence[Any], params: SamplingParams, *, logits_processors: Any = None
    ) -> list[list[Sample]]:
        out = []
        for p in prompts:
            if IM_START in params.stop:
                out.append([Sample("a b c ", 3, "stop", IM_START, (1, 1, 1))])
            elif params.n == 1:
                gold = "7" if "q7" in p else "1"
                out.append([Sample(f"Answer: {gold}", 2, "stop", None, (1, 1))])
            else:
                out.append(
                    [
                        Sample(f"Answer: {self.pool[i % len(self.pool)]}", 2, "stop", None, (1, 1))
                        for i in range(params.n)
                    ]
                )
        return out


def scorer(item: EvalItem, text: str) -> bool:
    return text.strip().endswith(item.answer)


def extractor(bench: str, text: str) -> str | None:
    return text.split("Answer:")[-1].strip() if "Answer:" in text else None


ITEMS = [EvalItem("a", "aime24", "q7", "7"), EvalItem("b", "aime24", "q1", "2")]


def test_evaluate_setting_metrics(tmp_path) -> None:  # type: ignore[no-untyped-def]
    r = evaluate_setting(
        Fake(),
        ITEMS,
        BudgetForcingConfig(),
        BudgetSetting(name="wait-2", num_ignore=2),
        scorer,
        n_resamples=200,
        out_path=tmp_path / "x.jsonl",
    )
    assert r.accuracy == 0.5 and r.correct == [True, False] and r.avg_ignored == 2
    assert r.avg_thinking_tokens == 3 * 3 + 2  # three rounds of 3 words + two "Wait"
    assert (tmp_path / "x.jsonl").exists()


def test_majority_curve_votes_over_first_k() -> None:
    gen = Fake(pool=["7", "7", "3", "3", "3"])
    rows = majority_curve(gen, ITEMS[:1], MajorityConfig(n_samples=5, ks=[2, 5]), extractor, scorer)
    assert [(r["k"], r["accuracy"]) for r in rows] == [(2, 1.0), (5, 0.0)]  # 7,7 → 7 ; 7,7,3,3,3 → 3
    assert rows[1]["total_output_tokens"] == 10


def test_paired_difference_against_s1k() -> None:
    a = evaluate_setting(
        Fake(), ITEMS, BudgetForcingConfig(), BudgetSetting(name="x"), scorer, n_resamples=100
    )
    b = evaluate_setting(
        Fake(),
        ITEMS,
        BudgetForcingConfig(),
        BudgetSetting(name="x"),
        lambda item, t: True,
        n_resamples=100,
    )
    ci = paired_difference(a, b, n_resamples=500)
    assert ci.estimate == -0.5 and ci.low <= -0.5 <= ci.high
