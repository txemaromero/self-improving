"""csia.reproduce: registry, steps, rendering, generated docs and the measured-results report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from csia.core.eval.references import ReferenceValue, Report
from csia.reproduce.docs import BEGIN, END, expected_files, render_doc, script_text, status
from csia.reproduce.extract import load_extractors, run_dir_of
from csia.reproduce.registry import ResultSpec, Step, load_registry
from csia.reproduce.render import (
    NotAvailable,
    Panel,
    Rendered,
    Series,
    measured,
    write_failure,
    write_outputs,
)
from csia.reproduce.report import build_report
from csia.reproduce.runner import reproduce, step_argv

ROOT = Path(__file__).resolve().parents[3]

# The main results of the thesis that csia.reproduce covers (one script each).
PROMPT_RESULTS = {
    *(f"fig2_{i}" for i in (2, 3, 4, 5, 6)),
    "figA_1",
    "figA_2",
    "figA_3",
    "tab2_3",
    "tab2_4",
    "tab3_1",
    "tabB_11",
    "tab3_2",
    "tab3_3",
    "fig3_3",
    *(f"figB_{i}" for i in (2, 3, 4, 5)),
    "tabB_1",
    *(f"fig4_{i}" for i in (3, 4, 5, 6, 7)),
    "tab4_1",
    "tab4_2",
    "figC_1",
}


def test_registry_covers_every_result_of_the_prompt_with_an_extractor() -> None:
    registry = load_registry()
    assert set(registry) == PROMPT_RESULTS
    assert set(load_extractors()) == PROMPT_RESULTS


def test_every_step_resolves(monkeypatch: pytest.MonkeyPatch) -> None:
    # Configs exist and validate; run directories are computable (no file is written).
    monkeypatch.chdir(ROOT)
    for spec in load_registry().values():
        for scale, plan in spec.scales.items():
            for st in plan.steps:
                if st.config is not None:
                    assert (ROOT / st.config).is_file(), f"{spec.id}/{scale}: missing {st.config}"
                if st.produces_run_dir:
                    run_dir_of(st, cwd=ROOT)


def test_every_command_exists() -> None:
    from typer.main import get_command

    from csia.cli import app

    root = get_command(app)
    for spec in load_registry().values():
        for scale, plan in spec.scales.items():
            for st in plan.steps:
                group = root.commands[st.argv[0]]  # type: ignore[attr-defined]
                cmd = group.commands.get(st.argv[1])
                assert cmd is not None, f"{spec.id}/{scale}: no command `csia {st.argv[0]} {st.argv[1]}`"
                opts = {o for p in cmd.params for o in p.opts}
                assert ("--dry-run" in opts) or not st.dry_run, f"{spec.id}: {st.argv[:2]} has no --dry-run"
                assert ("--yes" in opts) or not st.confirm, f"{spec.id}: {st.argv[:2]} has no --yes"


def test_step_parsing() -> None:
    st = Step(
        argv=["researcher", "search", "--env", "toy", "-c", "x.yaml", "--set", "a.b=1", "--out", "{work}/f"]
    )
    assert st.config == "x.yaml" and st.overrides == ["a.b=1", "env=toy"]
    assert st.render("w") == [
        "researcher",
        "search",
        "--env",
        "toy",
        "-c",
        "x.yaml",
        "--set",
        "a.b=1",
        "--out",
        "w/f",
    ]
    assert step_argv(st, Path("w"), dry_run=True, yes=True)[-2:] == ["--dry-run", "--yes"]
    nodry = Step(argv=["entigraph", "theory"], dry_run=False, confirm=False)
    assert step_argv(nodry, Path("w"), dry_run=True, yes=True) == ["entigraph", "theory"]
    with pytest.raises(ValueError, match="csia module"):
        Step(argv=["rm", "-rf"])


def test_spec_validation() -> None:
    plan = {"steps": [{"argv": ["entigraph", "theory"]}], "hardware": "CPU", "time": "1 s", "cost": "$0"}
    ok = ResultSpec.model_validate(
        {"id": "figA_3", "title": "t", "source": "s", "module": "entigraph", "scales": {"paper": plan}}
    )
    assert ok.label == "Fig. A.3" and ok.kind == "figure"
    assert ResultSpec.model_validate({**ok.model_dump(), "id": "tabB_11"}).label == "Tabla B.11"
    with pytest.raises(ValueError, match="paper-scale"):
        ResultSpec.model_validate({**ok.model_dump(), "scales": {"smoke": plan}})
    with pytest.raises(ValueError, match="not in module"):
        ResultSpec.model_validate({**ok.model_dump(), "module": "sbp"})
    with pytest.raises(ValueError, match="look like"):
        ResultSpec.model_validate({**ok.model_dump(), "id": "figure_2"})


def test_registry_order_follows_the_thesis() -> None:
    ids = list(load_registry())
    assert ids.index("fig2_2") < ids.index("tab2_3") < ids.index("fig3_3") < ids.index("figA_1")
    assert ids.index("figA_3") < ids.index("figB_2") < ids.index("figC_1")


def test_measured_never_invents_zeros() -> None:
    assert measured(None) is None and measured(float("nan")) is None
    assert measured(0.5, "%").value == 0.5  # type: ignore[union-attr]


def test_reference_series_need_a_source() -> None:
    with pytest.raises(ValueError, match="source"):
        Series("x", [1.0], [2.0], reference=True)
    with pytest.raises(ValueError, match="x values"):
        Series("x", [1.0, 2.0], [2.0])


def test_write_outputs_keeps_measured_and_reference_apart(tmp_path: Path) -> None:
    table = Report(title="T")
    table.add("acc", measured(0.5, "%"), ReferenceValue("k", 56.22, "Fig. 2.2", "%"))
    panel = Panel(
        "p",
        "x",
        "y",
        [
            Series("ours", [1.0, 2.0], [0.1, 0.2]),
            Series("thesis", [1.0], [0.3], reference=True, source="Fig. 2.2"),
        ],
    )
    paths = write_outputs(
        Rendered(tables=[table], panels=[panel], notes=["n"], data={"a": 1}),
        out_dir=tmp_path,
        result_id="fig2_2",
        heading="Fig. 2.2: t",
        source="Fig. 2.2 (L1396)",
        scale="smoke",
        meta={"steps_seconds": 1.0},
    )
    md = paths["md"].read_text(encoding="utf-8")
    assert "no son comparables" in md and "Medido:" in md and "Referencia (memoria):" in md
    assert md.index("| ours |") < md.index("Referencia (memoria):") < md.index("| thesis |")
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["ok"] and data["tables"][0]["rows"][0]["reference"]["value"] == 56.22
    assert paths["png"].stat().st_size > 1000  # matplotlib is in the dev extra
    # A later failure removes the stale Markdown and figure: no numbers survive a failed rebuild.
    write_failure(tmp_path, "fig2_2", "smoke", "missing run", {})
    assert not paths["md"].exists() and not paths["png"].exists()
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["ok"] is False


def test_fig_a3_smoke_end_to_end(tmp_path: Path) -> None:
    spec = load_registry()["figA_3"]
    out = reproduce(spec, "smoke", cwd=tmp_path, reports_dir=tmp_path / "reports", echo=lambda _: None)
    assert out is not None and out.ok, out.reason if out else None
    data = json.loads(out.paths["json"].read_text(encoding="utf-8"))
    measured_series = [s for s in data["panels"][0]["series"] if not s["reference"]]
    assert len(measured_series) == 2 and all(0 < y < 1 for s in measured_series for y in s["y"])
    assert data["steps_seconds"] > 0 and data["git_commit"]
    # Rendering again without the run's files fails cleanly instead of reusing old numbers.
    for f in (tmp_path / "artifacts" / "reproduce" / "smoke" / "figA_3").glob("*.json"):
        f.unlink()
    again = reproduce(spec, "smoke", render_only=True, cwd=tmp_path, reports_dir=tmp_path / "reports")
    assert again is not None and not again.ok and "not found" in again.reason


def test_dry_run_does_not_render(tmp_path: Path) -> None:
    spec = load_registry()["figA_3"]
    lines: list[str] = []
    assert (
        reproduce(spec, "paper", dry_run=True, cwd=tmp_path, reports_dir=tmp_path, echo=lines.append) is None
    )
    assert all(line.startswith("[dry-run] would run") for line in lines) and not list(
        tmp_path.glob("paper/*")
    )


def test_status_is_evidence_based(tmp_path: Path) -> None:
    spec = load_registry()["figA_3"]
    assert status(spec, tmp_path) == ("no ejecutado", "")
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke" / "figA_3.json").write_text(
        json.dumps({"ok": True, "steps_seconds": 90, "date": "2026-11-27 03:00 UTC"}), encoding="utf-8"
    )
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "figA_3.json").write_text(json.dumps({"ok": False}), encoding="utf-8")
    assert status(spec, tmp_path) == ("smoke", "2026-11-27")  # no resume duration (it misleads)


def test_generated_docs_and_scripts_are_up_to_date() -> None:
    stale = [
        p.relative_to(ROOT).as_posix()
        for p, text in expected_files(ROOT).items()
        if not p.exists() or p.read_text(encoding="utf-8") != text
    ]
    assert not stale, f"run `csia reproduce docs`: out of date {stale}"
    scripts = {p.stem for p in (ROOT / "scripts" / "reproduce").glob("*.sh")}
    assert scripts == set(load_registry())


def test_script_and_doc_rendering() -> None:
    spec = load_registry()["figA_3"]
    text = script_text(spec)
    assert text.startswith("#!/usr/bin/env bash") and 'reproduce run figA_3 "$@"' in text
    assert text.index("Escala paper") < text.index("Escala smoke")  # paper first
    doc = render_doc(f"# R\n\nintro\n\n{BEGIN}\nold\n{END}\n\nfin\n", Path("nonexistent"))
    assert doc.startswith("# R\n\nintro") and doc.rstrip().endswith("fin") and "old" not in doc


def test_report_gathers_only_built_results(tmp_path: Path) -> None:
    spec = load_registry()["figA_3"]
    reproduce(spec, "smoke", cwd=tmp_path, reports_dir=tmp_path / "reports", echo=lambda _: None)
    write_failure(tmp_path / "reports" / "paper", "figA_3", "paper", "no GPU", {})
    text = build_report(tmp_path / "reports", preface="Prefacio.")
    assert "Prefacio." in text and "## Escala smoke" in text and "(smoke/figA_3.png)" in text
    assert "**figA_3**: no GPU" in text and "no ejecutado" in text


def test_not_available_is_an_exception() -> None:
    assert issubclass(NotAvailable, Exception)
