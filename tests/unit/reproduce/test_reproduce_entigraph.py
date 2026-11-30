"""Extractors of the EntiGraph results (Ch. 2, App. A) on fixture run directories.

The fixtures mimic what the registry's smoke steps leave behind: ``reports/summary.json`` of ``entigraph run``,
``scale.json`` plus one ``summary.json`` per grid point of ``entigraph scale`` and ``doc_stats.jsonl`` of the
synth stage. Run directories are the ones the steps resolve to with the repository's configs copied to
``tmp_path``; no pipeline runs here.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest

from csia.core.config import load_config
from csia.entigraph.config import EntiGraphRunConfig
from csia.entigraph.scale import scale_run_dir
from csia.entigraph.theory import THESIS_FIT
from csia.reproduce.extract import Context, load_extractors, references, run_dir_of
from csia.reproduce.extract import entigraph as ex
from csia.reproduce.registry import Step, load_registry
from csia.reproduce.render import NotAvailable, Rendered
from csia.reproduce.runner import render_result

ROOT = Path(__file__).resolve().parents[3]
IDS = ("fig2_2", "fig2_3", "fig2_4", "fig2_5", "fig2_6", "tab2_3", "tab2_4", "figA_1", "figA_2", "figA_3")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A working directory with the repository's configs (the steps resolve their run dirs there)."""
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    return tmp_path


def _ctx(repo: Path, rid: str, scale: str = "smoke", steps: list[Step] | None = None) -> Context:
    spec = load_registry()[rid]
    plan = spec.scales[scale]  # type: ignore[index]
    return Context(spec=spec, scale=scale, steps=steps or plan.steps, work=repo / "work", cwd=repo)


def _cfg(repo: Path, step: Step) -> EntiGraphRunConfig:
    assert step.config is not None
    return load_config(repo / step.config, EntiGraphRunConfig, step.overrides)


def _qa(acc: float, parse: float = 0.0, n: int = 12) -> dict[str, Any]:
    return {
        "accuracy": acc,
        "ci_low": max(0.0, acc - 0.1),
        "ci_high": min(1.0, acc + 0.1),
        "n_questions": n,
        "parse_error_rate": parse,
        "no_valid_rate": parse,
    }


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _summary(repo: Path, step: Step, **data: Any) -> Path:
    run_dir = run_dir_of(step, cwd=repo)
    _write(run_dir / "reports" / "summary.json", data)
    return run_dir


def _scale(
    repo: Path,
    step: Step,
    acc: dict[int, float],
    *,
    parse: dict[int, float] | None = None,
    used: dict[int, int] | None = None,
    fit: Any = None,
) -> Path:
    """``scale.json`` and the per-point summaries of an ``entigraph scale`` step."""
    cfg = _cfg(repo, step)
    rows = []
    for n, a in acc.items():
        _write(
            repo / scale_run_dir(cfg, n) / "reports" / "summary.json",
            {"qa": {"cpt": _qa(a, (parse or {}).get(n, 0.0))}},
        )
        rows.append(
            {
                "tokens": n,
                "synthetic_tokens_used": (used or {}).get(n, n + 3),
                "accuracy": a,
                "ci": [a - 0.1, a + 0.1],
                "status": "ok",
            }
        )
    rows.append({"tokens": 10**9, "status": "missing"})  # a point that did not finish is left out
    run_dir = run_dir_of(step, cwd=repo)
    _write(
        run_dir / "scale.json",
        {"rows": rows, "mixture_exp_fit": fit or "not fitted: 3 completed points, 7 needed"},
    )
    return run_dir


def _series(rendered: Rendered, label: str) -> Any:
    """The series called ``label`` (or the only one whose label starts with it)."""
    every = [s for p in rendered.panels for s in p.series]
    (s,) = [s for s in every if s.label == label] or [s for s in every if s.label.startswith(label)]
    return s


def _rows(rendered: Rendered) -> dict[str, tuple[Any, Any]]:
    return {label: (m, r) for t in rendered.tables for label, m, r in t.rows}


# ------------------------------------------------------------------------------------------- registry
def test_registry_plans_and_extractors() -> None:
    reg = load_registry()
    extractors = load_extractors()
    for rid in IDS:
        assert rid in extractors, rid
        assert {"smoke", "paper"} <= set(reg[rid].scales), rid
    for rid in IDS[:-1]:
        assert "dev" in reg[rid].scales, rid
    # results that share a pipeline use the same step, so the later ones resume it
    for scale in ("smoke", "dev", "paper"):
        main = {tuple(reg[r].scales[scale].steps[0].argv) for r in ("fig2_2", "fig2_4", "fig2_6", "figA_2")}
        assert len(main) == 1, scale
    smoke_tab = reg["tab2_3"].scales["smoke"].steps[0]
    smoke_a1 = reg["figA_1"].scales["smoke"].steps[0]
    assert run_dir_of(smoke_tab, cwd=ROOT) == run_dir_of(smoke_a1, cwd=ROOT)  # synth is reused
    # the mixture-of-exponentials fit needs 7 points (Ap. A.5.1): every fig2_6 grid has them
    for scale, plan in reg["fig2_6"].scales.items():
        assert len(_cfg(ROOT, plan.steps[0]).scale.grid_tokens) >= 7, scale


def test_every_step_config_validates_at_every_scale() -> None:
    reg = load_registry()
    for rid in IDS[:-1]:
        for scale, plan in reg[rid].scales.items():
            for st in plan.steps:
                cfg = _cfg(ROOT, st)
                assert cfg.run.scale.value == scale, (rid, scale, st.shell())
    # the weak-generator arms of Fig. 2.4 run on a local vLLM server and get their own run names
    arms = [_cfg(ROOT, st) for st in reg["fig2_4"].scales["paper"].steps]
    assert [c.llm.model for c in arms] == ["gpt-4-turbo", *["meta-llama/Llama-3.1-8B-Instruct"] * 2]
    assert len({c.run.name for c in arms}) == 3
    assert arms[1].synth.entigraph.total_tokens == 334_000_000  # §2.5.1, L1526


def test_new_references_are_cited() -> None:
    refs = references("entigraph")
    assert (
        refs["rag/gpt4_oracle_recall8"].value == 100.0 and "L1680" in refs["rag/gpt4_oracle_recall8"].source
    )
    assert refs["quality/n_articles"].value == 265 and "L1316" in refs["quality/n_articles"].source
    assert refs["quality/raw_tokens_total_m"].value == 1.3
    assert refs["quality/entigraph_tokens_total_m"].value == 455


# ------------------------------------------------------------------------------------------- Fig. 2.2
def test_fig2_2(repo: Path) -> None:
    ctx = _ctx(repo, "fig2_2")
    scale, rephrase, raw = ctx.steps
    _scale(repo, scale, {1000: 0.25, 12000: 0.5}, used={12000: 9000})  # the corpus ran out at 9000 tokens
    _scale(repo, rephrase, {500: 0.3})
    _summary(repo, raw, qa={"base": _qa(0.4), "cpt": _qa(0.35)})
    out = ex.fig2_2(ctx)
    ent = _series(out, "EntiGraph CPT")
    assert not ent.reference and ent.y == [25.0, 50.0] and ent.x == [0.001, 0.009]
    assert ent.yerr == [pytest.approx((15.0, 35.0)), pytest.approx((40.0, 60.0))]
    assert _series(out, "Rephrase CPT").y == [30.0]
    gpt4 = _series(out, "GPT-4 libro cerrado")
    assert gpt4.reference and gpt4.y == [51.30, 51.30] and "L1333" in gpt4.source
    point = _series(out, "EntiGraph CPT, 455M")
    assert point.reference and point.x == [455.0] and point.y == [56.22]
    assert _series(out, "Raw CPT (35").y == [35.0, 35.0] and not _series(out, "Raw CPT (35").reference
    rows = _rows(out)
    base_m, base_r = rows["Modelo base (en la memoria: Llama 3 8B Base)"]
    assert base_m.value == 40.0 and base_r.value == 39.49
    top_m, top_r = rows["EntiGraph CPT, mayor punto de la rejilla (0,009 M tokens)"]
    assert top_m.value == 50.0 and top_m.n == 12 and top_r.value == 56.22
    assert rows["GPT-4 libro cerrado"][0] is None


def test_fig2_2_not_available_before_the_steps_ran(repo: Path) -> None:
    with pytest.raises(NotAvailable, match="does not exist"):
        ex.fig2_2(_ctx(repo, "fig2_2"))
    ctx = _ctx(repo, "fig2_2")
    run_dir = run_dir_of(ctx.steps[0], cwd=repo)
    _write(run_dir / "scale.json", {"rows": [{"tokens": 1000, "status": "missing"}], "mixture_exp_fit": "x"})
    with pytest.raises(NotAvailable, match="no completed grid point"):
        ex.fig2_2(ctx)


# ------------------------------------------------------------------------------------------- Fig. 2.3
def _claims(value: float, n: int = 3) -> dict[str, Any]:
    return {
        "value": value,
        "ci": None if math.isnan(value) else [value / 2, value * 2],
        "n_articles": 0 if math.isnan(value) else n,
    }


def test_fig2_3(repo: Path) -> None:
    ctx = _ctx(repo, "fig2_3")
    by_length = {
        "short": {"salient_claims": _claims(0.5), "false_claims": _claims(0.8)},
        "long": {"salient_claims": _claims(1.2), "false_claims": _claims(math.nan)},
    }
    for st in ctx.steps:
        _summary(
            repo,
            st,
            summarization={"enabled": True, "human": "fixture", "summarization": {"by_length": by_length}},
        )
    out = ex.fig2_3(ctx)
    ent = _series(out, "EntiGraph Instruct")
    assert not ent.reference and ent.x == [0.5] and ent.y == [0.8]  # the NaN long point is not drawn
    assert _series(out, "Raw Instruct").x == [0.5]
    ref = _series(out, "EntiGraph Instruct (corto")
    assert ref.reference and ref.x == [0.499, 1.181] and ref.y == [0.86, 3.95]
    assert _series(out, "Resumen humano").x == [1.0]
    rows = _rows(out)
    m, r = rows["EntiGraph Instruct, corto: afirmaciones salientes"]
    assert m.value == 0.5 and m.ci == (0.25, 1.0) and r.value == 0.499
    m, r = rows["EntiGraph Instruct, largo: afirmaciones falsas"]
    assert m is None and r.value == 3.95  # "no medido", never 0
    assert rows["Raw Instruct, corto: afirmaciones falsas"][1] is None  # no thesis value for Raw Instruct
    assert any("indefinido" in n for n in out.notes) and any("sustituto" in n for n in out.notes)


def test_fig2_3_needs_the_summarization_stage(repo: Path) -> None:
    ctx = _ctx(repo, "fig2_3")
    for st in ctx.steps:
        _summary(repo, st, summarization={"enabled": False})
    with pytest.raises(NotAvailable, match="disabled"):
        ex.fig2_3(ctx)


# ------------------------------------------------------------------------------------------- Fig. 2.4
def test_fig2_4_names_arms_by_generator(repo: Path) -> None:
    ctx = _ctx(repo, "fig2_4")
    for st in ctx.steps:
        _scale(repo, st, {1000: 0.2, 2000: 0.3})
    out = ex.fig2_4(ctx)
    assert _series(out, "EntiGraph con MockLLM").y == [20.0, 30.0]
    assert _series(out, "Rephrase con MockLLM")
    assert any("no compara generadores" in n for n in out.notes)
    rows = _rows(out)
    assert (
        rows["EntiGraph con MockLLM (0,002 M tokens)"][1] is None
    )  # only GPT-4-Turbo EntiGraph has a reference
    # a paper-like arm with GPT-4-Turbo next to a MockLLM arm: two generators, the reference row is filled
    gpt = Step(
        argv=[
            *ctx.steps[0].argv,
            "--set",
            "llm.backend=openai",
            "--set",
            "llm.model=gpt-4-turbo",
            "--set",
            "run.name=eg_gpt",
        ]
    )
    _scale(repo, gpt, {3000: 0.4})
    out = ex.fig2_4(_ctx(repo, "fig2_4", steps=[gpt, ctx.steps[1]]))
    assert not any("no compara" in n for n in out.notes)
    assert _rows(out)["EntiGraph con GPT-4-Turbo (0,003 M tokens)"][1].value == 56.22


# ------------------------------------------------------------------------------------------- Fig. 2.5
def test_fig2_5_separates_points_by_parse_errors(repo: Path) -> None:
    ctx = _ctx(repo, "fig2_5")
    scale, rephrase = ctx.steps
    _scale(repo, scale, {2000: 0.4, 12000: 0.5}, parse={2000: 0.5, 12000: 0.01})
    _summary(repo, rephrase, qa={"cpt": _qa(0.45, parse=0.02)}, synth={"synthetic_tokens": 2100})
    out = ex.fig2_5(ctx)
    assert _series(out, "EntiGraph CPT").y == [50.0]  # < 5 % parse errors (L1644-1646)
    assert _series(out, "EntiGraph CPT (≥ 5 %").y == [40.0]
    assert _series(out, "Rephrase con MockLLM").x == [2100 / 1e6]
    assert _series(out, "Llama 3 8B Base").y == [48.26, 48.26]
    rows = _rows(out)
    assert rows["EntiGraph CPT, mayor punto de la rejilla (0,012 M tokens)"][1].value == 53.87
    assert any("cumplen 1 de 2" in n for n in out.notes)


def test_fig2_5_rejects_a_quality_step(repo: Path) -> None:
    step = load_registry()["fig2_2"].scales["smoke"].steps[0]
    with pytest.raises(NotAvailable, match="Coursera"):
        ex.fig2_5(_ctx(repo, "fig2_5", steps=[step]))


# ------------------------------------------------------------------------------------------- Fig. 2.6
def test_fig2_6(repo: Path) -> None:
    ctx = _ctx(repo, "fig2_6")
    fit = {"a": 60.0, "b": [10.0, 5.0, 2.0], "r": [0.99, 0.9, 0.1], "rmse": 0.3}
    _scale(
        repo,
        ctx.steps[0],
        {n: 0.4 + 0.01 * k for k, n in enumerate([1000, 2000, 3000, 4500, 6000, 9000, 12000])},
        fit=fit,
    )
    out = ex.fig2_6(ctx)
    pts = _series(out, "EntiGraph CPT (puntos")
    assert pts.x[0] == 0.001 and len(pts.x) == 7  # grid sizes, as the fit of `entigraph scale`
    curve = _series(out, "Ajuste a los puntos")
    assert curve.y[0] == pytest.approx(60 - 10 * 0.99**0.001 - 5 * 0.9**0.001 - 2 * 0.1**0.001)
    thesis = _series(out, "Ajuste publicado")
    assert thesis.reference and "L4507" in thesis.source
    assert thesis.y[-1] == pytest.approx(float(THESIS_FIT.predict(455.0)))
    rows = _rows(out)
    assert rows["a"][0].value == 60.0 and rows["a"][1].value == 64.5456
    assert rows["r3"][0].value == 0.1 and rows["r3"][1].value == 0.0546
    assert rows["RMSE del ajuste (puntos %)"][1] is None
    assert not any("degenerado" in n for n in out.notes)
    # smoke models answer nothing: every point is 0 % and the fit is flagged as meaningless
    _scale(repo, ctx.steps[0], dict.fromkeys([1000, 2000, 3000, 4500, 6000, 9000, 12000], 0.0), fit=fit)
    assert any("degenerado" in n for n in ex.fig2_6(ctx).notes)


def test_fig2_6_without_fit(repo: Path) -> None:
    ctx = _ctx(repo, "fig2_6")
    _scale(repo, ctx.steps[0], {1000: 0.1})
    with pytest.raises(NotAvailable, match="7 needed"):
        ex.fig2_6(ctx)


# ------------------------------------------------------------------------------------------- tables
def test_tab2_3(repo: Path) -> None:
    ctx = _ctx(repo, "tab2_3")
    entigraph, rephrase = ctx.steps
    _summary(repo, entigraph, lexical={"2": 60.0, "4": 40.0, "8": 20.0, "16": 5.0})
    _summary(repo, rephrase, lexical={"2": 50.0, "4": 30.0, "8": 10.0, "16": 1.0})
    out = ex.tab2_3(ctx)
    assert any(n.startswith("Plan smoke: MockLLM") for n in out.notes)  # the plan's caveat travels along
    rows = _rows(out)
    m, r = rows["EntiGraph, n = 2"]
    assert m.value == 60.0 and m.unit == "%" and r.value == 23.40 and "L1610" in r.source
    m, r = rows["Rephrase, n = 16"]
    assert m.value == 1.0 and r.value == 0.22
    _summary(repo, rephrase, lexical={})
    with pytest.raises(NotAvailable, match="lexical"):
        ex.tab2_3(ctx)


def _rag(acc: float, recall: float) -> dict[str, Any]:
    return {
        "best": {"chunk_size": 256, "top_k": 2},
        "test": _qa(acc, n=22),
        "recall_at_8": recall,
        "oracle": {"test": _qa(0.9)},
    }


def test_tab2_4(repo: Path) -> None:
    ctx = _ctx(repo, "tab2_4")
    _summary(repo, ctx.steps[0], rag={"cpt": _rag(0.6, 0.98), "base": _rag(0.5, 0.97)})
    out = ex.tab2_4(ctx)
    rows = _rows(out)
    m, r = rows["EntiGraph CPT + RAG: precisión"]
    assert m.value == 60.0 and m.n == 22 and r.value == 62.60
    m, r = rows["EntiGraph CPT + RAG: Recall@8"]
    assert m.value == 98.0 and r.value == 99.63
    assert rows["GPT-4 + Oracle RAG: precisión"] == (None, references("entigraph")["rag/gpt4_oracle_acc"])
    assert rows["GPT-3.5 + Oracle RAG: Recall@8"][1].value == 100.0
    assert rows["Oracle RAG con EntiGraph CPT (no está en la memoria)"][0].value == 90.0
    _summary(repo, ctx.steps[0], rag={})
    with pytest.raises(NotAvailable, match="RAG"):
        ex.tab2_4(ctx)


# ------------------------------------------------------------------------------------------- Fig. A.1 and A.2
def test_fig_a1(repo: Path) -> None:
    ctx = _ctx(repo, "figA_1")
    with pytest.raises(NotAvailable):
        ex.fig_a1(ctx)
    run_dir = run_dir_of(ctx.steps[0], cwd=repo)
    stats = run_dir / "stages" / "synth" / "doc_stats.jsonl"
    stats.parent.mkdir(parents=True)
    docs = [
        {"uid": "a", "raw_tokens": 4000, "n_entities": 10, "synthetic_tokens": 2_000_000, "failed": False},
        {"uid": "b", "raw_tokens": 6000, "n_entities": 30, "synthetic_tokens": 1_000_000, "failed": False},
        {"uid": "c", "raw_tokens": 5000, "n_entities": 0, "synthetic_tokens": 0, "failed": True},
    ]
    stats.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")
    out = ex.fig_a1(ctx)
    assert [p.kind for p in out.panels] == ["hist"] * 3
    assert out.panels[0].series[0].y == [4.0, 6.0, 5.0] and out.panels[2].series[0].y == [2000.0, 1000.0]
    rows = _rows(out)
    assert rows["artículos"][0].value == 3 and rows["artículos"][1].value == 265
    assert rows["tokens por artículo (media)"][0].value == 5000.0
    assert (
        rows["tokens del corpus EntiGraph"][0].value == 3.0
        and rows["tokens del corpus EntiGraph"][1].value == 455
    )
    assert rows["artículos sin síntesis (fallos)"][0].value == 1


def test_fig_a2_and_render(repo: Path, tmp_path: Path) -> None:
    ctx = _ctx(repo, "figA_2")
    for st, acc in zip(ctx.steps, (0.3, 0.2, 0.4), strict=True):
        _scale(repo, st, {500: acc, 1000: acc + 0.05})
    out = ex.fig_a2(ctx)
    assert _series(out, "EntiGraph CPT").y == [30.0, 35.0]
    assert _series(out, "Rephrase CPT").y == [20.0, 25.0]
    assert _series(out, "QA SFT").y == [40.0, 45.0]
    assert _series(out, "EntiGraph CPT, 455M").reference
    # end to end through the renderer: Markdown with separate measured / reference columns and a JSON
    outcome = render_result(load_registry()["figA_2"], "smoke", cwd=repo, reports_dir=tmp_path / "reports")
    assert outcome.ok, outcome.reason
    md = outcome.paths["md"].read_text(encoding="utf-8")
    assert "Referencia (memoria)" in md and "56.22%" in md and "QA SFT" in md
    assert json.loads(outcome.paths["json"].read_text(encoding="utf-8"))["ok"] is True
