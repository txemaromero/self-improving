"""Generated documentation: the tables of docs/REPRODUCTION.md and one script per result.

Both are rebuilt from the registry by ``csia reproduce docs``; a test fails when they are out of date. The
"Estado" column is evidence-based: a result counts as reproduced at a scale only when
``reports/<scale>/<id>.json`` exists with ``ok: true`` (written by ``csia reproduce run``).
"""

from __future__ import annotations

import json
from pathlib import Path

from csia.reproduce.registry import SCALES, ResultSpec, load_registry

BEGIN = "<!-- BEGIN: generado por `csia reproduce docs`; no editar a mano -->"
END = "<!-- END: generado -->"
SCRIPTS_DIR = Path("scripts") / "reproduce"
DOC_PATH = Path("docs") / "REPRODUCTION.md"
MODULE_TITLES = {
    "entigraph": "Capítulo 2: EntiGraph (`csia.entigraph`)",
    "s1": "§3.1 y §4.4: s1 y *budget forcing* (`csia.s1`)",
    "sbp": "§3.2–3.6: SBP (`csia.sbp`)",
    "researcher": "Capítulo 4: investigador automático (`csia.researcher`)",
}
SCALE_ES = {"smoke": "smoke", "dev": "dev", "paper": "paper"}


def status(spec: ResultSpec, reports_dir: Path) -> tuple[str, str]:
    """(highest scale with a rendered result or "no ejecutado", the date it was built).

    No duration: a ``csia reproduce run`` that resumes finished stages takes seconds, which says nothing
    about the cost of the result (that is the registry's ``time``).
    """
    best, detail = "no ejecutado", ""
    for scale in SCALES:
        path = reports_dir / scale / f"{spec.id}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("ok"):
            best = SCALE_ES[scale]
            detail = str(data.get("date", ""))[:10]
    return best, detail


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def summary_table(specs: list[ResultSpec], reports_dir: Path) -> list[str]:
    lines = [
        "| Resultado | Script | Hardware (paper) | Tiempo (paper) | Coste API (paper) | Estado |",
        "|---|---|---|---|---|---|",
    ]
    for s in specs:
        paper = s.scales["paper"]
        st, detail = status(s, reports_dir)
        st_cell = st if not detail else f"{st} ({detail})"
        if st != "no ejecutado":
            scale = st
            st_cell = f"[{st_cell}](../reports/{scale}/{s.id}.md)"
        lines.append(
            f"| **{s.label}**: {_cell(s.title)} | [`{s.id}.sh`](../scripts/reproduce/{s.id}.sh) "
            f"| {_cell(paper.hardware)} | {_cell(paper.time)} | {_cell(paper.cost)} | {st_cell} |"
        )
    return lines


def detail_section(spec: ResultSpec) -> list[str]:
    lines = [f"#### {spec.label}: {spec.title}", "", f"Fuente: {spec.source}."]
    if spec.notes:
        lines += ["", _cell(spec.notes)]
    lines.append("")
    for scale in SCALES:
        plan = spec.scales.get(scale)  # type: ignore[call-overload]
        if plan is None:
            continue
        lines.append(
            f"- **{scale}**: {_cell(plan.hardware)} · {_cell(plan.time)} · coste: {_cell(plan.cost)}"
            + (f". {_cell(plan.notes)}" if plan.notes else "")
        )
        lines += [f"  - `{st.shell()}`" for st in plan.steps]
    return [*lines, ""]


def generated_block(reports_dir: Path) -> str:
    specs = list(load_registry().values())
    lines = [BEGIN, ""]
    for module, title in MODULE_TITLES.items():
        group = [s for s in specs if s.module == module]
        lines += [f"### {title}", "", *summary_table(group, reports_dir), ""]
    lines += ["### Detalle por resultado", ""]
    for s in specs:
        lines += detail_section(s)
    lines.append(END)
    return "\n".join(lines)


def render_doc(current: str, reports_dir: Path) -> str:
    """``current`` with the generated block replaced (or appended when the markers are missing)."""
    block = generated_block(reports_dir)
    if BEGIN in current and END in current:
        head, rest = current.split(BEGIN, 1)
        tail = rest.split(END, 1)[1]
        return head + block + tail
    return current.rstrip() + "\n\n" + block + "\n"


def script_text(spec: ResultSpec) -> str:
    lines = [
        "#!/usr/bin/env bash",
        f"# {spec.label}: {spec.title}",
        f"# Fuente: {spec.source}.",
        "#",
    ]
    for scale in reversed(SCALES):  # paper first: the scale that reproduces the thesis' numbers
        plan = spec.scales.get(scale)  # type: ignore[call-overload]
        if plan is None:
            continue
        lines += [
            f"# Escala {scale}: {' '.join(plan.hardware.split())}",
            f"#   tiempo: {' '.join(plan.time.split())}",
            f"#   coste:  {' '.join(plan.cost.split())}",
            *[f"#   {st.shell()}" for st in plan.steps],
        ]
    lines += [
        "#",
        f"# Uso: bash scripts/reproduce/{spec.id}.sh [--scale smoke|dev|paper] [--dry-run] [--yes]",
        "#   (por defecto, smoke). El resultado queda en reports/<escala>/" + spec.id + ".{md,json,png}.",
        f"# Generado por `csia reproduce docs` desde src/csia/reproduce/results/{spec.module}.yaml.",
        "set -euo pipefail",
        'cd "$(dirname "$0")/../.."',
        'if [ -z "${CSIA:-}" ]; then',
        "  if command -v csia >/dev/null 2>&1; then CSIA=csia; else CSIA='uv run csia'; fi",
        "fi",
        f'exec $CSIA reproduce run {spec.id} "$@"',
    ]
    return "\n".join(lines) + "\n"


def expected_files(root: Path = Path()) -> dict[Path, str]:
    """Every generated file and its expected content (scripts and docs/REPRODUCTION.md)."""
    out = {root / SCRIPTS_DIR / f"{s.id}.sh": script_text(s) for s in load_registry().values()}
    doc = root / DOC_PATH
    current = doc.read_text(encoding="utf-8") if doc.exists() else "# Reproducción\n"
    out[doc] = render_doc(current, root / "reports")
    return out


def write_docs(root: Path = Path()) -> list[Path]:
    """Write the generated files; returns those that changed. Stale scripts are removed."""
    changed = []
    expected = expected_files(root)
    for path, text in expected.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_bytes(text.encode("utf-8"))  # LF line endings on every platform
            changed.append(path)
    for stale in (root / SCRIPTS_DIR).glob("*.sh"):
        if stale not in expected:
            stale.unlink()
            changed.append(stale)
    return changed
