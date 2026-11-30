"""Evaluation of s1 models: budget-forcing sweeps (Fig. 4.4, 4.5a) and the majority-voting baseline
(Fig. 4.5b), with bootstrap confidence intervals (Table B.11).

* Decoding: temperature 0 (greedy), pass@1 (§4.4.2). Final evaluations in full precision (App. C.3;
  ``float32`` in the official commands) with fixed batch size / tensor parallelism (DECISIONS D-S1-9).
* A *setting* is one budget-forcing configuration (maximum thinking tokens, number of suppressed
  end-of-thinking delimiters). The official sweep used maximum caps 500 … 16,000 tokens and
  ``thinking_n_ignore`` 2/4/6 (``eval/commands.sh``).
* Majority voting: ``n`` samples at temperature 1 without budget forcing; accuracy of the vote over the
  first ``k`` samples for each ``k``; the x-axis of Fig. 4.5b is the total number of output tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.core.data import write_jsonl
from csia.core.eval import CI, bootstrap_ci, majority_vote, paired_bootstrap_diff
from csia.core.infer import Generator, SamplingParams
from csia.s1.data.schema import EvalItem
from csia.s1.infer.budget_forcing import BudgetForcer, BudgetForcingConfig
from csia.s1.prompts import DEFAULT_SYSTEM, IM_END, chat_prefix

# (item, model output) -> correct. The item carries the benchmark, the gold answer and the question (the
# official LLM processor needs GPQA's choices; D-S1-15).
Scorer = Callable[[EvalItem, str], bool]
Extractor = Callable[[str, str], str | None]  # (benchmark, model output) -> answer


class BudgetSetting(StrictModel):
    name: str
    max_thinking_tokens: int | None = Field(default=None, gt=0)
    num_ignore: int = Field(default=0, ge=0)
    min_thinking_tokens: int | None = Field(default=None, gt=0)


class MajorityConfig(StrictModel):
    enabled: bool = False
    n_samples: int = Field(default=64, gt=0)  # Fig. 4.5b
    ks: list[int] = Field(default_factory=lambda: [2, 4, 8, 16, 32, 64])  # Fig. 4.5b caption
    temperature: float = 1.0  # Fig. 4.5b
    max_new_tokens: int = Field(default=32_768, gt=0)
    benchmarks: list[str] = Field(default_factory=lambda: ["gpqa_diamond"])  # Fig. 4.5b panel


@dataclass
class SettingResult:
    benchmark: str
    setting: str
    accuracy: float
    ci: tuple[float, float]
    n: int
    avg_thinking_tokens: float
    avg_answer_tokens: float
    avg_ignored: float
    forced_exit_rate: float
    correct: list[bool] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("correct")
        return d


def prompts_for(items: Sequence[EvalItem], system: str | None = DEFAULT_SYSTEM) -> list[str]:
    return [chat_prefix(it.question, system) for it in items]


def rule_scorer(item: EvalItem, text: str) -> bool:
    """Rule-based scoring (``eval.answer_extractor: rules``, D-S1-15)."""
    from csia.s1.eval.grading import is_correct

    return is_correct(item.benchmark, text, item.answer)


def evaluate_setting(
    generator: Generator,
    items: Sequence[EvalItem],
    base: BudgetForcingConfig,
    setting: BudgetSetting,
    scorer: Scorer,
    *,
    system: str | None = DEFAULT_SYSTEM,
    n_resamples: int = 10_000,
    out_path: str | Path | None = None,
) -> SettingResult:
    cfg = base.model_copy(
        update={
            "max_thinking_tokens": setting.max_thinking_tokens,
            "num_ignore": setting.num_ignore,
            "min_thinking_tokens": setting.min_thinking_tokens,
        }
    )
    samples = BudgetForcer(generator, cfg).run(prompts_for(items, system))
    correct = [scorer(it, s.answer) for it, s in zip(items, samples, strict=True)]
    n = max(1, len(items))
    ci = bootstrap_ci([float(c) for c in correct], n_resamples=n_resamples) if correct else None
    if out_path is not None:
        write_jsonl(
            out_path,
            (
                {
                    "id": it.id,
                    "correct": c,
                    "thinking_tokens": s.thinking_tokens,
                    "n_ignored": s.n_ignored,
                    "forced_exit": s.forced_exit,
                    "answer": s.answer[-2000:],
                }
                for it, s, c in zip(items, samples, correct, strict=True)
            ),
        )
    return SettingResult(
        benchmark=items[0].benchmark if items else "",
        setting=setting.name,
        accuracy=ci.estimate if ci else float("nan"),
        ci=(ci.low, ci.high) if ci else (float("nan"), float("nan")),
        n=len(items),
        avg_thinking_tokens=sum(s.thinking_tokens for s in samples) / n,
        avg_answer_tokens=sum(s.answer_tokens for s in samples) / n,
        avg_ignored=sum(s.n_ignored for s in samples) / n,
        forced_exit_rate=sum(s.forced_exit for s in samples) / n,
        correct=correct,
    )


def majority_curve(
    generator: Generator,
    items: Sequence[EvalItem],
    cfg: MajorityConfig,
    extractor: Extractor,
    scorer: Scorer,
    *,
    system: str | None = DEFAULT_SYSTEM,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Accuracy of the majority vote over the first k of ``n_samples`` temperature-1 samples (Fig. 4.5b)."""
    params = SamplingParams(
        n=cfg.n_samples,
        temperature=cfg.temperature,
        max_new_tokens=cfg.max_new_tokens,
        stop=(IM_END,),
        seed=seed,
    )
    outs = generator.generate(prompts_for(items, system), params)
    rows = []
    for k in sorted(k for k in cfg.ks if k <= cfg.n_samples):
        correct, tokens = [], 0
        for it, samples in zip(items, outs, strict=True):
            subset = samples[:k]
            tokens += sum(s.num_tokens for s in subset)
            answers = [extractor(it.benchmark, s.text) for s in subset]
            voted = majority_vote(answers, seed=seed)
            # the voted answer is scored against the gold with the benchmark's equivalence
            correct.append(voted is not None and scorer(it, f"Answer: {voted}"))
        acc = sum(correct) / max(1, len(correct))
        rows.append({"k": k, "accuracy": acc, "total_output_tokens": tokens, "n": len(correct)})
    return rows


def paired_difference(a: SettingResult, b: SettingResult, *, n_resamples: int = 10_000) -> CI:
    """95% paired-bootstrap CI of accuracy(a) − accuracy(b) on the same items (Table B.11)."""
    return paired_bootstrap_diff(
        [float(x) for x in a.correct], [float(x) for x in b.correct], n_resamples=n_resamples
    )
