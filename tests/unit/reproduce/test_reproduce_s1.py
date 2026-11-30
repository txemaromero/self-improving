"""Extractors of the s1 results (Table 3.1, Table B.11, Fig. 4.4, Fig. 4.5) on fixture run directories.

The fixtures mimic ``reports/summary.json`` and ``config.resolved.yaml`` of a ``csia s1 run``; no pipeline
runs here. The run directory is the one the registry's smoke step resolves to (configs copied to tmp_path).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from csia.core.config.loader import dump_yaml
from csia.reproduce.extract import Context, references, run_dir_of
from csia.reproduce.extract import s1 as ex
from csia.reproduce.registry import load_registry
from csia.reproduce.render import NotAvailable, Rendered
from csia.reproduce.runner import render_result

ROOT = Path(__file__).resolve().parents[3]
S1_IDS = ("tab3_1", "tabB_11", "fig4_4", "fig4_5")
SETTINGS = [
    {"name": "no-forcing"},
    {"name": "max-16", "max_thinking_tokens": 16},
    {"name": "wait-2", "num_ignore": 2},
]


def _setting(
    bench: str, name: str, acc: float, think: float, *, n: int = 4, ignored: float = 0.0
) -> dict[str, Any]:
    return {
        "benchmark": bench,
        "setting": name,
        "accuracy": acc,
        "ci": [max(0.0, acc - 0.25), min(1.0, acc + 0.25)],
        "n": n,
        "avg_thinking_tokens": think,
        "avg_answer_tokens": 8.0,
        "avg_ignored": ignored,
        "forced_exit_rate": 0.5,
    }


def _bench(bench: str, *, wait_ignored: float = 2.0) -> dict[str, Any]:
    return {
        "no-forcing": _setting(bench, "no-forcing", 0.5, 48.0),
        "max-16": _setting(bench, "max-16", 0.25, 16.0),
        "wait-2": _setting(bench, "wait-2", 0.75, 60.0, ignored=wait_ignored),
    }


def _summary(**overrides: Any) -> dict[str, Any]:
    results: dict[str, Any] = {
        "base": {"aime24": _bench("aime24"), "gpqa_diamond": _bench("gpqa_diamond")},
        "s1k": {"aime24": _bench("aime24"), "gpqa_diamond": _bench("gpqa_diamond")},
        "random": {"aime24": {"no-forcing": _setting("aime24", "no-forcing", 0.25, 40.0)}},
        "majority_vote": {
            "base": {
                "gpqa_diamond": [
                    {"k": 2, "accuracy": 0.25, "total_output_tokens": 256, "n": 4},
                    {"k": 4, "accuracy": 0.5, "total_output_tokens": 512, "n": 4},
                ]
            }
        },
    }
    data: dict[str, Any] = {
        "select": {"s1k": {"n": 40}, "random": {"n": 40}},
        "eval": {
            "results": results,
            "paired_vs_s1k": {"random": {"aime24": {"diff": -0.25, "ci": [-0.5, 0.0]}}},
        },
    }
    for key, value in overrides.items():
        data["eval"][key] = value
    return data


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A working directory with the repository's configs (the smoke steps resolve their run dirs there)."""
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    return tmp_path


def _ctx(
    repo: Path, result_id: str, summary: dict[str, Any] | None = None, *, scale: str = "smoke"
) -> Context:
    spec = load_registry()[result_id]
    steps = spec.scales[scale].steps  # type: ignore[index]
    if summary is not None:
        run_dir = run_dir_of(steps[0], cwd=repo)
        (run_dir / "reports").mkdir(parents=True, exist_ok=True)
        (run_dir / "reports" / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (run_dir / "config.resolved.yaml").write_text(
            dump_yaml({"eval": {"settings": SETTINGS}}), encoding="utf-8"
        )
    return Context(spec=spec, scale=scale, steps=steps, work=repo / "work", cwd=repo)


def _rows(rendered: Rendered, title_part: str) -> list[tuple[str, Any, Any]]:
    (table,) = [t for t in rendered.tables if title_part in t.title]
    return table.rows


# ------------------------------------------------------------------------------------------- registry
def test_registry_plans() -> None:
    reg = load_registry()
    for rid in S1_IDS:
        assert set(reg[rid].scales) == {"smoke", "dev", "paper"}, rid
    # Table 3.1, Fig. 4.4 and Fig. 4.5 share one run per scale, so the later ones resume it.
    for scale in ("smoke", "dev", "paper"):
        argvs = {tuple(reg[r].scales[scale].steps[0].argv) for r in ("tab3_1", "fig4_4", "fig4_5")}
        assert len(argvs) == 1, scale
    # The smoke ablations add 59K-full, which configs/s1/ablations_smoke.yaml leaves out.
    smoke = reg["tabB_11"].scales["smoke"].steps[0]
    assert any("full" in o for o in smoke.overrides if o.startswith("select.ablations"))


def test_references_cover_the_tables_and_figures() -> None:
    refs = references("s1")
    for bench in ("aime24", "math500", "gpqa_diamond"):
        for _, _, key, _ in ex.TABLE_3_1:
            assert f"{bench}/{key}" in refs, (bench, key)
        for _, key in ex.ABLATIONS.values():
            assert {f"{bench}/{key}", f"{bench}/{key}_ci_low", f"{bench}/{key}_ci_high"} <= set(refs)
            assert refs[f"{bench}/{key}_ci_low"].value <= refs[f"{bench}/{key}_ci_high"].value
    figure_keys = [k for k in refs if k.startswith("fig4_")]
    assert len(figure_keys) == 2 * (5 + 7 + 5 + 7 + 3 + 6)
    for k in figure_keys:  # values read from a figure are marked approximate and come in pairs
        assert refs[k].note == "approximate", k
        other = (
            k.replace("/tokens", "/accuracy") if k.endswith("/tokens") else k.replace("/accuracy", "/tokens")
        )
        assert other in refs, k
    assert refs["gpqa_diamond/o1"].value == 77.3 and "L2010" in refs["gpqa_diamond/o1"].source


# ------------------------------------------------------------------------------------------- Table 3.1
def test_tab3_1_measures_only_s1_and_its_base(repo: Path) -> None:
    out = ex.tab3_1(_ctx(repo, "tab3_1", _summary()))
    rows = _rows(out, "AIME 2024")
    assert [r[0].split(" (")[0] for r in rows] == [label for label, *_ in ex.TABLE_3_1]
    by = {r[0].split(" (")[0]: r for r in rows}
    assert by["s1-32B"][1].value == 50.0 and by["s1-32B"][1].ci == (25.0, 75.0) and by["s1-32B"][1].n == 4
    assert by["s1-32B"][2].value == 50.0 and "L2027" in by["s1-32B"][2].source
    assert by["Qwen2.5-32B-Instruct"][1].value == 50.0 and by["Qwen2.5-32B-Instruct"][2].value == 26.7
    assert by["o1"][1] is None and by["o1"][2].value == 74.4  # reference only
    assert all(r[1] is None for r in _rows(out, "MATH 500"))  # not evaluated: "no medido", never 0
    (n_row, *others) = _rows(out, "# ex.")
    assert n_row[1].value == 0.04 and n_row[1].unit == "K" and n_row[2].value == 1 and n_row[2].unit == "K"
    assert all(r[1] is None for r in others) and {r[0] for r in others} == {
        "Bespoke-32B",
        "Sky-T1",
        "r1-distill",
        "r1",
    }
    assert any("D-S1-10" in n for n in out.notes)


def test_tab3_1_without_the_run_is_not_available(repo: Path) -> None:
    with pytest.raises(NotAvailable, match="does not exist"):
        ex.tab3_1(_ctx(repo, "tab3_1"))


def test_tab3_1_needs_s1k_or_base(repo: Path) -> None:
    summary = _summary()
    summary["eval"]["results"] = {"random": summary["eval"]["results"]["random"]}
    with pytest.raises(NotAvailable, match="neither"):
        ex.tab3_1(_ctx(repo, "tab3_1", summary))


# ------------------------------------------------------------------------------------------- Table B.11
def test_tab_b11_pairs_each_ablation_with_s1k(repo: Path) -> None:
    out = ex.tab_b11(_ctx(repo, "tabB_11", _summary()))
    by = {r[0]: r for r in _rows(out, "AIME 2024")}
    acc = by["1K-random: exactitud"]
    assert acc[1].value == 25.0 and acc[2].value == 36.7
    lo, hi = by["1K-random − s1K: extremo inferior del IC"], by["1K-random − s1K: extremo superior del IC"]
    assert (lo[1].value, hi[1].value) == (-50.0, 0.0)
    assert (lo[2].value, hi[2].value) == (-26.7, -3.3)
    assert by["1K-diverse: exactitud"][1] is None and by["1K-diverse: exactitud"][2].value == 26.7
    assert by["59K-full − s1K: extremo superior del IC"][2].value == 20.0
    assert by["s1K: exactitud"][1].value == 50.0 and by["s1K: exactitud"][2].value == 50.0
    assert out.data["setting"] == "no-forcing"
    assert any("1K-random − s1K en AIME 2024: -25,0 pp" in n for n in out.notes)
    assert any("No evaluados" in n and "59K-full" in n for n in out.notes)


def test_tab_b11_needs_an_ablation(repo: Path) -> None:
    with pytest.raises(NotAvailable, match="no ablation"):
        ex.tab_b11(_ctx(repo, "tabB_11", _summary(paired_vs_s1k={})))


# ------------------------------------------------------------------------------------------- Fig. 4.4
def test_fig4_4_plots_s1k_settings_against_the_thesis_points(repo: Path) -> None:
    out = ex.fig4_4(_ctx(repo, "fig4_4", _summary()))
    assert [p.title for p in out.panels] == [
        ex.PANEL_TITLES[b] for b in ("math500", "aime24", "gpqa_diamond")
    ]
    math, aime, gpqa = out.panels
    assert all(s.reference for s in math.series)  # MATH500 not evaluated: thesis points only
    (meas,) = [s for s in aime.series if not s.reference]
    assert meas.x == [16.0, 48.0, 60.0] and meas.y == [25.0, 50.0, 75.0] and meas.yerr is not None
    (ref,) = [s for s in aime.series if s.reference]
    assert len(ref.x) == 7 and ref.y[-1] == 56.7 and "aproximada" in ref.source
    assert len(next(s for s in gpqa.series if s.reference).x) == 5
    assert all(p.logx for p in out.panels)
    assert any("max-16 (tope de 16 tok) → 16 tok, 25,0 %" in n for n in out.notes)


def test_fig4_4_needs_the_s1k_model(repo: Path) -> None:
    summary = _summary()
    del summary["eval"]["results"]["s1k"]
    with pytest.raises(NotAvailable, match="s1K"):
        ex.fig4_4(_ctx(repo, "fig4_4", summary))


# ------------------------------------------------------------------------------------------- Fig. 4.5
def test_fig4_5_sequential_and_parallel_scaling(repo: Path) -> None:
    out = ex.fig4_5(_ctx(repo, "fig4_5", _summary()))
    seq, par = out.panels
    (a,) = [s for s in seq.series if not s.reference]
    assert a.x == [16.0, 48.0, 60.0]
    assert len(next(s for s in seq.series if s.reference).x) == 7
    bf, mv = (s for s in par.series if not s.reference)
    assert bf.x == [64.0, 192.0, 240.0]  # avg thinking tokens × n, as in the thesis
    assert mv.x == [256.0, 512.0] and mv.y == [25.0, 50.0]
    refs = [s for s in par.series if s.reference]
    assert [len(s.x) for s in refs] == [3, 6] and refs[1].x[-1] == 8_150_000
    assert not any("ningún «Wait»" in n for n in out.notes)


def test_fig4_5_flags_wait_settings_that_never_waited(repo: Path) -> None:
    summary = _summary()
    summary["eval"]["results"]["s1k"]["aime24"] = _bench("aime24", wait_ignored=0.0)
    del summary["eval"]["results"]["majority_vote"]
    out = ex.fig4_5(_ctx(repo, "fig4_5", summary))
    assert any("ningún «Wait»" in n for n in out.notes)
    assert any("Voto mayoritario no ejecutado" in n for n in out.notes)
    assert len([s for s in out.panels[1].series if not s.reference]) == 1


def test_fig4_5_not_available_without_any_curve(repo: Path) -> None:
    summary = _summary()
    summary["eval"]["results"] = {"base": summary["eval"]["results"]["base"]}
    with pytest.raises(NotAvailable, match="majority"):
        ex.fig4_5(_ctx(repo, "fig4_5", summary))


def test_render_writes_the_figure(repo: Path) -> None:
    _ctx(repo, "fig4_5", _summary())
    outcome = render_result(load_registry()["fig4_5"], "smoke", cwd=repo, reports_dir=repo / "reports")
    assert outcome.ok, outcome.reason
    md = outcome.paths["md"].read_text(encoding="utf-8")
    assert "Referencia (memoria):" in md and "aproximada" in md
    assert outcome.paths["png"].stat().st_size > 1000
