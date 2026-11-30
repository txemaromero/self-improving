"""Human factuality audit of the synthetic corpus (§2.5.2).

Thesis procedure: split the EntiGraph corpus into sentences, sample 150 at random, label each as
subjective or not and, among non-subjective sentences, whether it is supported by the article. Reported:
proportion subjective (0.532, CI [0.455, 0.610]) and factuality rate = supported / non-subjective (0.944,
CI [0.889, 0.986]), with 95% bootstrap intervals. The sentence splitter and the number of bootstrap
resamples are unspecified (verification report, item 18): a regex splitter and 10,000 resamples are used.

Workflow: :func:`export_sample` writes a CSV with empty ``subjective``/``supported`` columns for annotators
(the source article is included for reference); :func:`score_annotations` reads it back.
"""

from __future__ import annotations

import csv
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from csia.core.data import read_sharded_jsonl
from csia.core.eval import bootstrap_ci
from csia.core.repro import derive_seed

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“(])")
_HEADER = re.compile(r"^#+ .*$", re.MULTILINE)
FIELDS = ["id", "doc", "sentence", "subjective", "supported", "article"]


def split_sentences(text: str) -> list[str]:
    text = _HEADER.sub(" ", text)
    return [s.strip() for s in _SENT.split(" ".join(text.split())) if len(s.strip().split()) >= 3]


def export_sample(
    corpus_dir: str | Path,
    out_csv: str | Path,
    *,
    n: int = 150,  # §2.5.2
    seed: int = 0,
    articles: Mapping[str, str] | None = None,
) -> int:
    sentences = [
        (rec["doc"], s) for rec in read_sharded_jsonl(corpus_dir) for s in split_sentences(rec["text"])
    ]
    rng = random.Random(derive_seed(seed, "factuality-sample"))
    picked = rng.sample(sentences, min(n, len(sentences)))
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for i, (doc, sent) in enumerate(picked):
            w.writerow(
                {
                    "id": i,
                    "doc": doc,
                    "sentence": sent,
                    "subjective": "",
                    "supported": "",
                    "article": (articles or {}).get(doc, ""),
                }
            )
    return len(picked)


def _bool(value: str) -> bool | None:
    v = value.strip().lower()
    if v in ("1", "y", "yes", "true", "t", "si", "sí"):
        return True
    if v in ("0", "n", "no", "false", "f"):
        return False
    return None


@dataclass(frozen=True)
class FactualityScores:
    n_annotated: int
    proportion_subjective: float
    subjective_ci: tuple[float, float]
    n_objective: int
    factuality_rate: float
    factuality_ci: tuple[float, float]


def score_annotations(csv_path: str | Path, *, n_resamples: int = 10_000, seed: int = 0) -> FactualityScores:
    with Path(csv_path).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    subj = [_bool(r["subjective"]) for r in rows]
    annotated = [s for s in subj if s is not None]
    if not annotated:
        raise ValueError(f"{csv_path}: no annotated rows (fill the 'subjective' column with yes/no)")
    supported = [_bool(r["supported"]) for r, s in zip(rows, subj, strict=True) if s is False]
    objective = [v for v in supported if v is not None]
    if not objective:
        raise ValueError(f"{csv_path}: no non-subjective row has a 'supported' label")
    sci = bootstrap_ci([1.0 if s else 0.0 for s in annotated], n_resamples=n_resamples, seed=seed)
    fci = bootstrap_ci([1.0 if v else 0.0 for v in objective], n_resamples=n_resamples, seed=seed)
    return FactualityScores(
        len(annotated), sci.estimate, (sci.low, sci.high), len(objective), fci.estimate, (fci.low, fci.high)
    )
