"""QA accuracy benchmarks of Table 3.2 (§3.4.1).

"We evaluate QA accuracy on 4) Hard scientific reasoning with ARC-Challenge [...]; 5) Easy scientific
reasoning with ARC-Easy [...]; 6) Scientific QA with SciQ [...]; 7) Common sense reasoning with Winogrande
[...]; 8) Reading comprehension with TriviaQA [...]; 9) Openbook QA with WebQS [...]. We directly evaluate
the pretrained model with either zero-shot or few-shot prompts." (memoria.txt L2289-2294). The shots are
in Table 3.2's row labels: ARC-C, ARC-E, SciQ and Winogrande 0-shot; TriviaQA and WebQS 1-shot.

The thesis does not name the evaluation harness for SBP; lm-evaluation-harness (EleutherAI, MIT) is our
choice (DECISIONS D-SBP-10), installed with the ``eval`` extra and imported lazily. Task names
(lm-eval 0.4.x): ``arc_challenge``, ``arc_easy``, ``sciq``, ``winogrande``, ``triviaqa``, ``webqs``.
The thesis does not say which metric is reported for the multiple-choice tasks (``acc`` or
``acc_norm``); the default is ``acc`` (configurable), and ``exact_match`` for TriviaQA and WebQS.
Accuracies are returned in percent, as in Table 3.2.

:func:`evaluate_multiple_choice` is a small built-in log-likelihood evaluator (same scoring as lm-eval's
multiple-choice tasks: sum of the choice's token log-probabilities given the context; ``acc_norm`` divides
by the choice's length in characters) for ``smoke`` runs without lm-eval, with
:func:`synthetic_mc_items`.
"""

from __future__ import annotations

import importlib
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from csia.core.config.schema import StrictModel
from csia.sbp.eval.perplexity import continuation_logprobs

#: Shots per task, from Table 3.2's row labels (L2386-2406).
QA_TASKS: dict[str, int] = {
    "arc_challenge": 0,
    "arc_easy": 0,
    "sciq": 0,
    "winogrande": 0,
    "triviaqa": 1,
    "webqs": 1,
}
DEFAULT_METRICS: dict[str, str] = {
    "arc_challenge": "acc",
    "arc_easy": "acc",
    "sciq": "acc",
    "winogrande": "acc",
    "triviaqa": "exact_match",
    "webqs": "exact_match",
}


class LmEvalNotInstalled(ImportError):
    pass


class QAHarnessConfig(StrictModel):
    tasks: dict[str, int] = Field(default_factory=lambda: dict(QA_TASKS))
    metrics: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_METRICS))
    batch_size: int | str = 8
    device: str = "cpu"
    dtype: Literal["float32", "bfloat16", "float16", "auto"] = "float32"
    limit: int | None = Field(default=None, gt=0)  # per task, for quick checks
    seed: int = 0
    as_percent: bool = True


def _import_lm_eval() -> Any:
    try:
        return importlib.import_module("lm_eval")
    except ImportError as exc:
        raise LmEvalNotInstalled(
            "lm-evaluation-harness is not installed; install the 'eval' extra (uv sync --extra eval, or "
            "pip install 'csia[eval]') to run the QA benchmarks, or use evaluate_multiple_choice for smoke"
        ) from exc


def extract_accuracies(results: Mapping[str, Mapping[str, Any]], cfg: QAHarnessConfig) -> dict[str, float]:
    """``{task: metric value}`` from lm-eval's ``results`` section (keys like ``"acc,none"`` or
    ``"exact_match,remove_whitespace"``; the first non-stderr key of the configured metric wins)."""
    out: dict[str, float] = {}
    for task in cfg.tasks:
        metric = cfg.metrics.get(task, "acc")
        entry = results.get(task)
        if entry is None:
            raise KeyError(f"lm-eval returned no result for task {task!r}")
        keys = [k for k in entry if k == metric or (k.startswith(metric + ",") and "stderr" not in k)]
        if not keys:
            raise KeyError(f"task {task!r} has no metric {metric!r}; available: {sorted(entry)}")
        value = float(entry[keys[0]])
        out[task] = 100.0 * value if cfg.as_percent else value
    return out


def run_lm_eval(model_dir: str | Path, cfg: QAHarnessConfig | None = None) -> dict[str, float]:
    """Run the QA tasks with lm-evaluation-harness on a local HF model directory; one call per number of
    shots. Returns ``{task: accuracy}`` (percent by default)."""
    cfg = cfg or QAHarnessConfig()
    lm_eval = _import_lm_eval()
    model_args = f"pretrained={Path(model_dir).as_posix()},dtype={cfg.dtype}"
    by_shots: dict[int, list[str]] = {}
    for task, shots in cfg.tasks.items():
        by_shots.setdefault(shots, []).append(task)
    results: dict[str, Mapping[str, Any]] = {}
    for shots, tasks in sorted(by_shots.items()):
        out = lm_eval.simple_evaluate(
            model="hf",
            model_args=model_args,
            tasks=tasks,
            num_fewshot=shots,
            batch_size=cfg.batch_size,
            device=cfg.device,
            limit=cfg.limit,
            random_seed=cfg.seed,
            numpy_random_seed=cfg.seed,
            torch_random_seed=cfg.seed,
            fewshot_random_seed=cfg.seed,
        )
        results.update(out["results"])
    return extract_accuracies(results, cfg)


# --------------------------------------------------------------------------- built-in MC evaluator
@dataclass(frozen=True)
class MCItem:
    context: str
    choices: tuple[str, ...]
    gold: int


@dataclass(frozen=True)
class MCResult:
    acc: float
    acc_norm: float
    n: int
    predictions: tuple[int, ...]
    predictions_norm: tuple[int, ...]

    def to_dict(self, *, as_percent: bool = True) -> dict[str, float]:
        k = 100.0 if as_percent else 1.0
        return {"acc": k * self.acc, "acc_norm": k * self.acc_norm, "n": float(self.n)}


def evaluate_multiple_choice(
    model: Any,
    tokenizer: Any,
    items: Sequence[MCItem],
    *,
    delimiter: str = " ",
    add_bos: bool = True,
    max_length: int | None = None,
    batch_size: int = 8,
    device: str = "cpu",
) -> MCResult:
    """Pick the choice with the highest ``log p(delimiter + choice | context)`` (``acc``) or the highest
    log-probability per character (``acc_norm``)."""
    if not items:
        raise ValueError("no items")
    requests = [(it.context, delimiter + c) for it in items for c in it.choices]
    scores = continuation_logprobs(
        model,
        tokenizer,
        requests,
        add_bos=add_bos,
        max_length=max_length,
        batch_size=batch_size,
        device=device,
    )
    preds, preds_norm, pos = [], [], 0
    for it in items:
        lls = [s.logprob for s in scores[pos : pos + len(it.choices)]]
        normed = [ll / max(1, len(delimiter + c)) for ll, c in zip(lls, it.choices, strict=True)]
        preds.append(max(range(len(lls)), key=lls.__getitem__))
        preds_norm.append(max(range(len(normed)), key=normed.__getitem__))
        pos += len(it.choices)
    acc = sum(p == it.gold for p, it in zip(preds, items, strict=True)) / len(items)
    acc_norm = sum(p == it.gold for p, it in zip(preds_norm, items, strict=True)) / len(items)
    return MCResult(acc, acc_norm, len(items), tuple(preds), tuple(preds_norm))


_SUBJECTS = ("the cat", "a dog", "the model", "my friend", "the teacher", "a robot")
_VERBS = ("sees", "finds", "likes", "follows", "reads", "builds")
_OBJECTS = (
    "a red ball",
    "the blue sky",
    "a long story",
    "the small house",
    "a bright star",
    "the green field",
)


def synthetic_mc_items(n: int, seed: int, *, n_choices: int = 4) -> list[MCItem]:
    """Four-choice completions in the vocabulary of :func:`csia.core.demo.synthetic_corpus` (``smoke``);
    the gold choice is drawn at random, so an untrained model scores about chance."""
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        context = f"{rng.choice(_SUBJECTS).capitalize()} {rng.choice(_VERBS)}"
        choices = tuple(rng.sample(_OBJECTS, n_choices))
        items.append(MCItem(context, choices, rng.randrange(n_choices)))
    return items
