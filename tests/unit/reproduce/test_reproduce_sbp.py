"""Extractors of the SBP results (csia.reproduce.extract.sbp) on fixture run directories.

Each fixture writes the stage markers (``stages/<stage>/_SUCCESS``) and files the SBP pipeline writes, under
a run directory computed from the real smoke configs with ``run.storage_root`` moved into ``tmp_path``.
No pipeline runs here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from csia.reproduce.extract import Context, load_extractors, run_dir_of
from csia.reproduce.registry import Step, load_registry
from csia.reproduce.render import NotAvailable, Rendered, write_outputs

ROOT = Path(__file__).resolve().parents[3]
SMOKE = (ROOT / "configs" / "sbp" / "scale200b_smoke.yaml").as_posix()
MIXTURE = (ROOT / "configs" / "sbp" / "mixture_smoke.yaml").as_posix()


def _step(tmp: Path, config: str, command: str = "eval", *extra: str) -> Step:
    sets = [f"run.storage_root={(tmp / 'artifacts').as_posix()}", *extra]
    return Step(argv=["sbp", command, "-c", config, *[a for s in sets for a in ("--set", s)]])


def _ctx(tmp: Path, rid: str, steps: list[Step], scale: str = "smoke") -> Context:
    spec = load_registry()[rid]
    return Context(spec=spec, scale=scale, steps=steps, work=tmp / "work", cwd=tmp)


def _marker(run_dir: Path, stage: str, outputs: dict[str, Any]) -> None:
    d = run_dir / "stages" / stage
    d.mkdir(parents=True, exist_ok=True)
    (d / "_SUCCESS").write_text(json.dumps({"config_hash": "x", "outputs": outputs}), encoding="utf-8")


def _mixture(fraction: float) -> dict[str, Any]:
    return {"mixture": {"synthetic_fraction": fraction, "total_tokens": 122880, "steps": 60}}


def _ppl(value: float, nll: float | None = None) -> dict[str, float]:
    return {"token_perplexity": value, "nll_per_token": math.log(value) if nll is None else nll}


def _arm(
    heldout: float, mc: float, curve: list[tuple[int, float]] | None = None, **extra: Any
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "heldout": _ppl(heldout),
        "mmlu_5shot_synthetic": _ppl(heldout * 50),
        "qa": {"synthetic_mc": {"acc": mc, "acc_norm": mc, "n": 16.0}},
        **extra,
    }
    out: dict[str, Any] = {"metrics": metrics, "tokens_seen": 122880}
    if curve is not None:
        out["curve"] = [{"tokens_seen": t, "loss": v} for t, v in curve]
    return out


def _main_run(tmp: Path, *, curves: bool = True) -> tuple[Step, Path]:
    step = _step(tmp, SMOKE)
    run_dir = run_dir_of(step, cwd=tmp)

    def curve(a: float) -> list[tuple[int, float]] | None:
        return [(40960, a + 0.5), (81920, a + 0.1), (122880, a)] if curves else None

    _marker(run_dir, "baseline", _mixture(0.0))
    _marker(run_dir, "oracle", _mixture(0.0))
    _marker(run_dir, "sbp", {"arms": {"sbp": _mixture(0.375)}, "short_synthetic": []})
    results = {
        "baseline": _arm(68.0, 25.0, curve(4.22)),
        "oracle": _arm(67.0, 31.25, curve(4.20)),
        "sbp": _arm(66.0, 31.25, curve(4.19)),
    }
    _marker(run_dir, "eval", {"results": results})
    return step, run_dir


def _render(ctx: Context) -> Rendered:
    return load_extractors()[ctx.spec.id](ctx)


def _rows(rendered: Rendered, table: int = 0) -> dict[str, tuple[Any, Any]]:
    return {label: (m, r) for label, m, r in rendered.tables[table].rows}


# --------------------------------------------------------------------------- Table 3.2
def test_tab3_2_smoke_shows_every_thesis_row_and_measures_stand_ins(tmp_path: Path) -> None:
    step, _ = _main_run(tmp_path)
    out = _render(_ctx(tmp_path, "tab3_2", [step]))
    assert [t.title.split(" (")[0] for t in out.tables[:3]] == [
        "Tabla 3.2, escala 200B",
        "Tabla 3.2, escala 1T",
        "Tabla 3.2, escala 1T",
    ]
    main = _rows(out)
    m, r = main["OpenWebText2 ↓: línea base"]
    assert m is None and r.value == 5.74  # thesis value shown even when not measured
    assert main["Media QA: % del Δ del oráculo que capta SBP"][1].value == 42.0
    assert all(m is None for m, _ in main.values())  # smoke measures no thesis benchmark
    stand = _rows(out, 3)
    assert stand["heldout del pool (perplejidad por token) ↓: Δ SBP"][0].value == pytest.approx(-2.0)
    assert stand["heldout del pool (perplejidad por token) ↓: Δ oráculo"][0].value == pytest.approx(-1.0)
    assert stand["opción múltiple sintética (exactitud, %) ↑: Δ SBP"][0].value == pytest.approx(6.25)
    assert all(r is None for _, r in stand.values())  # stand-ins never get a thesis value


def test_tab3_2_reuses_the_table_arithmetic_on_thesis_like_values(tmp_path: Path) -> None:
    # harness QA with the 200B values of Table 3.2 as "measured": the captured share is the text's 42 %
    step = _step(tmp_path, SMOKE, "eval", "eval.qa=harness")
    run_dir = run_dir_of(step, cwd=tmp_path)
    from csia.reproduce.extract import references

    refs = references("sbp")
    qa = ("arc_challenge", "arc_easy", "sciq", "winogrande", "triviaqa", "webqs")

    def arm(col: str) -> dict[str, Any]:
        def val(m: str) -> float:
            base = refs[f"table3_2/200b/{m}/baseline"].value
            return base if col == "baseline" else base + refs[f"table3_2/200b/{m}/{col}"].value

        return {
            "metrics": {"openwebtext2": _ppl(val("openwebtext2")), "qa": {m: val(m) for m in qa}},
            "tokens_seen": 1,
        }

    _marker(
        run_dir,
        "eval",
        {"results": {"baseline": arm("baseline"), "sbp": arm("sbp_delta"), "oracle": arm("oracle_delta")}},
    )
    rows = _rows(_render(_ctx(tmp_path, "tab3_2", [step])))
    assert rows["OpenWebText2 ↓: Δ SBP"][0].value == pytest.approx(-0.53)
    assert rows["WebQS (1-shot) ↑: Δ oráculo"][0].value == pytest.approx(10.83)
    pct = rows["Media QA: % del Δ del oráculo que capta SBP"][0].value
    assert round(pct) == 42  # 2.32 / 5.54 (L2412), up to the table's rounding
    assert rows["LAMBADA ↓: línea base"][0] is None  # not evaluated: "no medido", never 0


def test_tab3_2_not_available_without_the_eval_stage(tmp_path: Path) -> None:
    step = _step(tmp_path, SMOKE)
    run_dir_of(step, cwd=tmp_path).mkdir(parents=True)
    with pytest.raises(NotAvailable, match="_SUCCESS"):
        _render(_ctx(tmp_path, "tab3_2", [step]))


# --------------------------------------------------------------------------- Fig. 3.3
def test_fig3_3_curves_in_percent_of_budget_with_thesis_points(tmp_path: Path) -> None:
    step, _ = _main_run(tmp_path)
    out = _render(_ctx(tmp_path, "fig3_3", [step]))
    panel, d_sbp, d_oracle = out.panels
    assert panel.logx and d_sbp.logx
    measured = [s for s in panel.series if not s.reference]
    refs = [s for s in panel.series if s.reference]
    assert [s.label.split(" (")[0] for s in measured] == ["línea base", "SBP", "oráculo"]
    assert measured[0].x == pytest.approx([100 / 3, 200 / 3, 100.0])
    assert measured[1].y[-1] == pytest.approx(4.19)
    assert len(refs) == 3 and all(len(s.x) == 6 for s in refs)
    assert refs[0].x[0] == pytest.approx(100 * 2000 * 8388608 / 200e9)  # step 2,000 = 16.78B tokens
    assert refs[2].y[-1] == pytest.approx(2.258)  # oracle, last marker
    # SBP − baseline: measured and thesis differences; the thesis one changes sign (SBP ends below)
    m, r = d_sbp.series
    assert m.y == pytest.approx([-0.03] * 3) and not m.reference
    assert r.reference and r.y[0] > 0 > r.y[-1] and r.y[-1] == pytest.approx(2.371 - 2.448)
    assert d_oracle.series[1].y[-1] == pytest.approx(2.258 - 2.448)
    assert any("por debajo" in n for n in out.notes)


def test_fig3_3_not_available_without_curves(tmp_path: Path) -> None:
    step, _ = _main_run(tmp_path, curves=False)
    with pytest.raises(NotAvailable, match="curves"):
        _render(_ctx(tmp_path, "fig3_3", [step]))


# --------------------------------------------------------------------------- Table 3.3
def _rate(rate: float, n: int = 40) -> dict[str, Any]:
    return {"rate": rate, "ci": [max(0.0, rate - 0.05), min(1.0, rate + 0.05)], "n": n}


def test_tab3_3_rates_in_percent_next_to_the_thesis(tmp_path: Path) -> None:
    step = _step(tmp_path, SMOKE, "run")
    run_dir = run_dir_of(step, cwd=tmp_path)
    dup = {"duplicate_fraction": 0.002, "n_docs": 1000}
    rows = {
        "synthetic": {
            "repetition": _rate(0.1),
            "duplicate_1m": dup,
            "non_factual": _rate(0.05),
            "pair_irrelevance": _rate(0.25),
            "pair_copying": _rate(0.0),
        },
        "real": {"repetition": _rate(0.02), "duplicate_1m": dup, "non_factual": _rate(0.0)},
    }
    _marker(run_dir, "analysis", {"quality": {"rows": rows}})
    rep = _rows(_render(_ctx(tmp_path, "tab3_3", [step])))
    m, r = rep["escala 200B / Pair-irrelevance ↓"]
    assert m.value == pytest.approx(25.0) and m.ci == pytest.approx((20.0, 30.0)) and r.value == 25.6
    assert rep["escala 200B / Duplicate@1M ↓"][0].value == pytest.approx(0.2)
    assert rep["escala 1T (6B) / Non-factual ↓"][0] is None
    assert rep["escala 1T (6B) / Non-factual ↓"][1].value == 6.5
    assert rep["datos reales / Repetition ↓"][0].value == pytest.approx(2.0)
    assert "datos reales / Pair-copying ↓" not in rep  # n.a. for real data in the thesis


def test_tab3_3_not_available_before_the_analysis_stage(tmp_path: Path) -> None:
    step, _ = _main_run(tmp_path)
    with pytest.raises(NotAvailable):
        _render(_ctx(tmp_path, "tab3_3", [step]))


# --------------------------------------------------------------------------- Fig. B.2
def _pairing(run_dir: Path) -> None:
    edges = [round(0.025 * i, 3) for i in range(41)]
    counts = [0] * 40
    counts[12], counts[13], counts[30] = 30, 10, 60  # 0.30-0.35 and 0.75-0.775
    stats = {
        "n_candidates": 100,
        "n_above_alpha": 60,
        "n_removed_near_duplicates": 3,
        "n_pairs": 57,
        "alpha": 0.75,
        "embedder": "hash-bow:d256:s0",
        "ann": {"top_k": 20},
        "candidate_similarity_histogram": {
            "edges": edges,
            "counts": counts,
            "below": 0,
            "above": 0,
            "total": 100,
        },
        "near_duplicate_rate_by_bin": [
            {"bin_lo": 0.7, "bin_hi": 0.75, "n_above_alpha": 0, "n_removed": 0, "rate": None},
            {"bin_lo": 0.75, "bin_hi": 0.8, "n_above_alpha": 60, "n_removed": 3, "rate": 0.05},
        ],
    }
    _marker(run_dir, "pairing", {"n_pairs": 57})
    (run_dir / "stages" / "pairing" / "stats.json").write_text(json.dumps(stats), encoding="utf-8")


def test_fig_b2_three_panels_with_judged_rates(tmp_path: Path) -> None:
    step = _step(tmp_path, SMOKE, "pair-analysis")
    run_dir = run_dir_of(step, cwd=tmp_path)
    _pairing(run_dir)
    bins = [
        {"bin_lo": 0.3, "bin_hi": 0.35, "n": 5, "n_flagged": 0, "rate": 0.0},
        {"bin_lo": 0.95, "bin_hi": 1.0, "n": 4, "n_flagged": 3, "rate": 0.75},
    ]
    _marker(
        run_dir,
        "pair_bins",
        {
            "n_samples": 9,
            "pair_copying_by_bin": bins,
            "pair_irrelevance_by_bin": bins[:1],
            "judge": "mock/mock-judge",
        },
    )
    out = _render(_ctx(tmp_path, "figB_2", [step]))
    pa, pb, pc = out.panels
    hist = pa.series[0]
    share = {round(x, 3): y for x, y in zip(hist.x, hist.y, strict=True)}
    assert share[0.325] == pytest.approx(0.4) and share[0.775] == pytest.approx(0.6)  # 30 + 10 and 60 of 100
    assert sum(hist.y) == pytest.approx(1.0)
    judged = pb.series[0]
    assert judged.label == "juez Pair-copying" and judged.x == pytest.approx([0.325, 0.975])
    assert any(s.label.startswith("eliminados por shingles") and s.y == [0.05] for s in pb.series)
    assert [s.reference for s in pc.series] == [False, True]
    assert all(s.source for p in out.panels for s in p.series if s.reference)
    ref_b = next(s for s in pb.series if s.reference)
    assert dict(zip(ref_b.x, ref_b.y, strict=True))[1.0] == pytest.approx(0.933)


def test_fig_b2_without_the_judge_stage_builds_what_it_can(tmp_path: Path) -> None:
    step = _step(tmp_path, SMOKE, "pair-analysis")
    _pairing(run_dir_of(step, cwd=tmp_path))
    out = _render(_ctx(tmp_path, "figB_2", [step]))
    assert all(s.reference for s in out.panels[2].series)  # (c) has only the thesis curve
    assert any("pair-analysis" in n for n in out.notes)


def test_fig_b2_not_available_without_pairing(tmp_path: Path) -> None:
    step, _ = _main_run(tmp_path)
    with pytest.raises(NotAvailable):
        _render(_ctx(tmp_path, "figB_2", [step]))


# --------------------------------------------------------------------------- Figs. B.3-B.5
def _mixture_run(tmp: Path) -> Step:
    step = _step(tmp, MIXTURE)
    run_dir = run_dir_of(step, cwd=tmp)
    _marker(run_dir, "baseline", _mixture(0.0))
    _marker(run_dir, "oracle", {"skipped": True})
    arms = {"sbp": _mixture(0.375), "sbp-15360": _mixture(0.125), "sbp-30720": _mixture(0.25)}
    _marker(run_dir, "sbp", {"arms": arms, "short_synthetic": []})
    results = {
        "baseline": _arm(68.0, 25.0),
        "sbp-15360": _arm(63.0, 31.25),
        "sbp-30720": _arm(61.5, 25.0),
        "sbp": _arm(66.0, 31.25),
    }
    _marker(run_dir, "eval", {"results": results})
    return step


def test_fig_b3_sweep_from_the_mixture_run_and_oracle_from_the_main_run(tmp_path: Path) -> None:
    main, _ = _main_run(tmp_path)
    mix = _mixture_run(tmp_path)
    out = _render(_ctx(tmp_path, "figB_3", [main, mix]))
    titles = [p.title for p in out.panels]
    assert titles[0].startswith("heldout del pool")  # only measured metrics get a panel
    held = out.panels[0]
    sbp = held.series[0]
    assert sbp.x == pytest.approx([0.0, 12.5, 25.0, 37.5]) and sbp.y == pytest.approx(
        [68.0, 63.0, 61.5, 66.0]
    )
    assert held.series[1].label == "oráculo" and held.series[1].y == [67.0, 67.0]
    rows = _rows(out)
    m, r = rows["OpenWebText2 ↓, 75B (37,5 %)"]
    assert m is None and r.value == pytest.approx(5.21)
    assert rows["WebQS (1-shot) ↑, oráculo"][1].value == pytest.approx(8.56 + 10.83)


def test_fig_b4_keeps_only_the_1t_fractions(tmp_path: Path) -> None:
    main, _ = _main_run(tmp_path)
    mix = _mixture_run(tmp_path)
    out = _render(_ctx(tmp_path, "figB_4", [main, mix]))
    assert out.panels[0].series[0].x == pytest.approx([0.0, 12.5, 25.0])
    rows = _rows(out)
    assert rows["Fracción sintética con la mejor exactitud QA media"][1].value == 12.5
    assert rows["Fracción sintética con la mejor exactitud QA media"][0] is None  # no thesis QA in smoke
    assert any("Fig. B.3" in n for n in out.notes)
    out6 = _render(_ctx(tmp_path, "figB_5", [main, mix]))
    assert _rows(out6)["Fracción sintética con la mejor exactitud QA media"][1].value == 25.0


def test_fig_b3_not_available_without_a_sweep(tmp_path: Path) -> None:
    step = _step(tmp_path, MIXTURE)
    run_dir = run_dir_of(step, cwd=tmp_path)
    _marker(run_dir, "baseline", _mixture(0.0))
    _marker(run_dir, "eval", {"results": {"baseline": _arm(68.0, 25.0)}})
    with pytest.raises(NotAvailable, match="fewer than two arms"):
        _render(_ctx(tmp_path, "figB_3", [step]))


# --------------------------------------------------------------------------- Table B.1
def test_tab_b1_means_next_to_the_thesis(tmp_path: Path) -> None:
    step = _step(tmp_path, SMOKE, "pair-analysis")
    run_dir = run_dir_of(step, cwd=tmp_path)
    sim = {
        name: {"name": name, "mean": mean, "std": 0.1, "n": 40}
        for name, mean in (
            ("paired", 0.78),
            ("random", 0.18),
            ("generated_sbp", 0.6),
            ("generated_random", 0.54),
        )
    }
    _marker(
        run_dir,
        "random_pairs",
        {"similarity": sim, "embedder": "hash-bow:d256:s0", "random_synth": {"pairs": 218, "steps": 28}},
    )
    out = _render(_ctx(tmp_path, "tabB_1", [step]))
    rows = _rows(out)
    m, r = rows["Generated (Random): media"]
    assert m.value == pytest.approx(0.54) and m.n == 40 and r.value == 0.32
    assert rows["Paired docs: media"][1].value == 0.79
    assert rows["Random docs: desviación típica (la memoria no la da)"][1] is None
    # the report keeps measured and reference columns apart
    paths = write_outputs(
        out, out_dir=tmp_path / "rep", result_id="tabB_1", heading="T", source="s", scale="smoke", meta={}
    )
    assert "| Generated (Random): media | 0.54 (n=40) | 0.32 |" in paths["md"].read_text(encoding="utf-8")


def test_tab_b1_not_available_without_the_ablation(tmp_path: Path) -> None:
    step, _ = _main_run(tmp_path)
    with pytest.raises(NotAvailable, match="pair-analysis"):
        _render(_ctx(tmp_path, "tabB_1", [step]))
