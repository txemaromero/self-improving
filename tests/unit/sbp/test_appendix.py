"""Appendix analyses of ``csia sbp pair-analysis`` (App. B.1.1 Fig. B.2, App. B.1.3 Table B.1) and the
OpenWebText2 loss curve of Fig. 3.3. MockLLM judges only; no model is trained here."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

import csia.sbp.analysis.judge_mock  # noqa: F401 - registers the judge responders
from csia.cli import app
from csia.core.config import load_config
from csia.core.config.schema import LLMConfig
from csia.core.data import write_jsonl
from csia.core.llm import LLMClient
from csia.sbp.analysis.appendix import (
    PAIR_BINS_JSON,
    estimate_pair_bins_cost,
    judge_bin_samples,
    random_index_pairs,
    run_pair_bins,
    sample_rows,
    similarity_sets,
)
from csia.sbp.analysis.judges import JudgeSettings
from csia.sbp.analysis.quality_metrics import QualityConfig
from csia.sbp.config import SBPRunConfig

ROOT = Path(__file__).resolve().parents[3]
SMOKE = ROOT / "configs" / "sbp" / "scale200b_smoke.yaml"
GARDEN = (
    "The garden soil needs compost before the tomato seedlings go in, and every gardener knows that roots "
    "grow deeper when the soil is loose, rich and watered early in the morning before the summer heat."
)
MOUNTAIN = (
    "Climbers reached the summit ridge after a cold night in the valley hut, roped together across the "
    "glacier while fresh snow covered the trail markers and the guide checked every anchor twice."
)
GARDEN_2 = (
    "Tomato plants in a small garden benefit from compost and loose soil; water the roots early and the "
    "seedlings will grow strong through the summer."
)


def _records() -> list[dict[str, Any]]:
    return [
        {"bin_lo": 0.95, "bin_hi": 1.0, "d1": 0, "d2": 1, "sim": 0.99, "text1": GARDEN, "text2": GARDEN},
        {"bin_lo": 0.3, "bin_hi": 0.35, "d1": 0, "d2": 2, "sim": 0.31, "text1": GARDEN, "text2": MOUNTAIN},
        {"bin_lo": 0.6, "bin_hi": 0.65, "d1": 0, "d2": 3, "sim": 0.62, "text1": GARDEN, "text2": GARDEN_2},
    ]


def test_random_index_pairs_keep_d1_and_never_pair_a_document_with_itself() -> None:
    pairs = np.array([[0, 1], [2, 3], [0, 4], [4, 2]], dtype=np.int64)
    rnd = random_index_pairs(pairs, 5, seed=0)
    assert rnd.shape == (4, 2) and rnd.dtype == np.int64
    assert (rnd[:, 0] == pairs[:, 0]).all() and (rnd[:, 1] != rnd[:, 0]).all()
    assert ((rnd >= 0) & (rnd < 5)).all()
    assert (random_index_pairs(pairs, 5, seed=0) == rnd).all()
    with pytest.raises(ValueError, match="two documents"):
        random_index_pairs(pairs, 1, seed=0)


def test_sample_rows_is_seeded_and_capped() -> None:
    assert sample_rows(5, None, 0) == [0, 1, 2, 3, 4] and sample_rows(3, 10, 0) == [0, 1, 2]
    a = sample_rows(100, 7, 1)
    assert a == sorted(set(a)) and len(a) == 7 and a == sample_rows(100, 7, 1)


def test_similarity_sets_build_the_four_columns_of_table_b1() -> None:
    texts = [f"doc {i}" for i in range(6)]
    pairs = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int64)
    synthetic = [{"d1": 1, "text": "gen a"}, {"d1": 2, "text": "gen b"}]
    random_syn = [{"d1": 3, "text": "rnd a"}]
    sets = similarity_sets(texts, pairs, synthetic, random_syn, samples=2, seed=0)
    assert list(sets) == ["paired", "random", "generated_sbp", "generated_random"]
    assert len(sets["paired"]) == 2 and all(
        p in [("doc 0", "doc 1"), ("doc 2", "doc 3"), ("doc 4", "doc 5")] for p in sets["paired"]
    )
    assert [d1 for d1, _ in sets["random"]] == [d1 for d1, _ in sets["paired"]]  # same seeds, random targets
    assert sets["generated_sbp"] == [("doc 1", "gen a"), ("doc 2", "gen b")]
    assert sets["generated_random"] == [("doc 3", "rnd a")]


def test_judge_bin_samples_flags_copies_and_irrelevant_pairs() -> None:
    q = QualityConfig(judge=JudgeSettings(bootstrap_resamples=100))
    client = LLMClient(LLMConfig(retry_initial_s=0, retry_max_s=0, cache_dir=None))
    judged = judge_bin_samples(client, _records(), q)
    assert all("text1" not in r and "text2" not in r for r in judged)
    assert [r["pair_copying"] for r in judged] == [True, False, False]
    assert [r["pair_irrelevance"] for r in judged] == [False, True, False]


def test_run_pair_bins_writes_per_bin_rates(tmp_path: Path) -> None:
    cfg = load_config(SMOKE, SBPRunConfig, ["judge.cache_dir=null"])
    samples = tmp_path / "bin_samples.jsonl"
    write_jsonl(samples, _records())
    out = run_pair_bins(cfg, samples_path=samples, out_dir=tmp_path)
    assert out["n_samples"] == 3 and out["judge"] == "mock/mock-judge"
    copying = {r["bin_lo"]: r["rate"] for r in out["pair_copying_by_bin"]}
    irrelevance = {r["bin_lo"]: r["rate"] for r in out["pair_irrelevance_by_bin"]}
    assert copying == {0.3: 0.0, 0.6: 0.0, 0.95: 1.0} and irrelevance == {0.3: 1.0, 0.6: 0.0, 0.95: 0.0}
    saved = json.loads((tmp_path / PAIR_BINS_JSON).read_text(encoding="utf-8"))
    assert saved["pair_copying_by_bin"] == out["pair_copying_by_bin"]
    assert (tmp_path / "judged.jsonl").exists()


def test_pair_bins_cost_and_missing_texts() -> None:
    q = QualityConfig()
    est = estimate_pair_bins_cost(_records(), q, model="claude-opus-5-5")
    assert est.n_requests == 6 and est.usd is not None and est.usd > 0  # two judges per sampled pair
    with pytest.raises(ValueError, match="include_text"):
        estimate_pair_bins_cost([{"bin_lo": 0.3, "bin_hi": 0.35, "d1": 0, "d2": 1}], q, model="mock")


def test_heldout_curve_uses_the_named_evaluation_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import csia.sbp.eval.perplexity as perplexity
    import csia.sbp.pipeline as pipeline
    from csia.sbp.eval.config import heldout_curve

    class Model:
        def eval(self) -> None:
            pass

    class Result:
        def __init__(self, texts: list[str]) -> None:
            self.nll_per_token = float(len(texts))

    snap = tmp_path / "step-0000010"
    snap.mkdir()
    (snap / "snapshot.json").write_text(json.dumps({"tokens_seen": 640}), encoding="utf-8")
    monkeypatch.setattr(pipeline, "load_model", lambda *a, **k: Model())
    monkeypatch.setattr(perplexity, "evaluate_perplexity", lambda model, tok, texts, cfg: Result(texts))
    cfg = load_config(SMOKE, SBPRunConfig, [])
    final = {
        "tokens_seen": 1280,
        "metrics": {"heldout": {"nll_per_token": 9.0}, "openwebtext2": {"nll_per_token": 2.5}},
    }
    owt2 = heldout_curve(cfg, [str(snap)], final, None, ["a", "b"], key="openwebtext2")
    assert owt2 == [{"tokens_seen": 640, "loss": 2.0}, {"tokens_seen": 1280, "loss": 2.5}]
    assert heldout_curve(cfg, [str(snap)], final, None, ["a"])[-1]["loss"] == 9.0  # default: heldout


def test_pair_analysis_dry_run_lists_the_appendix_stages(tmp_path: Path) -> None:
    res = CliRunner().invoke(
        app,
        [
            "sbp",
            "pair-analysis",
            "-c",
            str(SMOKE),
            "--set",
            f"run.storage_root={tmp_path.as_posix()}",
            "--dry-run",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "pair_bins" in res.output and "random_pairs" in res.output
    plain = CliRunner().invoke(
        app, ["sbp", "run", "-c", str(SMOKE), "--set", f"run.storage_root={tmp_path.as_posix()}", "--dry-run"]
    )
    assert plain.exit_code == 0 and "pair_bins" not in plain.output  # `sbp run` keeps its stages
    assert not any(tmp_path.iterdir())
