"""The measured-results report (``reports/dev_results.md``).

It gathers what ``csia reproduce run`` rendered under ``reports/<scale>/``: only results that were
actually built from runs on this repository, with the machine and commit they ran on. Results that could
not be built are listed with the reason; scales that were not run are said to be not run.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from csia.reproduce.registry import SCALES, load_registry

INTRO = """\
# Resultados medidos

Este informe lo genera `csia reproduce report` a partir de `reports/<escala>/<id>.json`, que escribe
`csia reproduce run`. Solo contiene valores medidos en ejecuciones de este repositorio. Los valores de la
memoria van siempre en su propia columna («Referencia (memoria)») o, en las figuras, como series
punteadas marcadas «(memoria)».
"""


def _load(reports_dir: Path, scale: str) -> dict[str, dict[str, Any]]:
    out = {}
    for path in sorted((reports_dir / scale).glob("*.json")):
        out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return out


def _body(md: str, scale: str) -> str:
    """A rendered result's Markdown, demoted one heading level, with figure links relative to reports/."""
    md = re.sub(r"^(#+) ", lambda m: "#" * (len(m.group(1)) + 2) + " ", md, flags=re.M)
    return re.sub(r"\]\(([^/)]+\.png)\)", rf"]({scale}/\1)", md)


def build_report(reports_dir: Path, *, preface: str = "") -> str:
    registry = load_registry()
    lines = [INTRO]
    if preface:
        lines += [preface.strip(), ""]
    by_scale = {s: _load(reports_dir, s) for s in SCALES}
    envs = [r for results in by_scale.values() for r in results.values() if r.get("ok")]
    if envs:
        latest = max(envs, key=lambda r: r.get("date", ""))
        lines += [
            "## Entorno de la última ejecución",
            "",
            *[
                f"- {k}: {latest[k]}"
                for k in ("date", "git_commit", "platform", "python", "cpu", "gpu", "packages")
                if k in latest
            ],
            "",
        ]
    lines += ["## Resumen", "", "| Resultado | " + " | ".join(SCALES) + " |", "|---|" + "---|" * len(SCALES)]
    for rid, spec in registry.items():
        cells = []
        for scale in SCALES:
            r = by_scale[scale].get(rid)
            if r is None:
                cells.append("no ejecutado")
            elif r.get("ok"):
                cells.append(f"[medido](#{rid}-{scale})")
            else:
                cells.append("no disponible")
        lines.append(f"| {spec.label}: {spec.title} | " + " | ".join(cells) + " |")
    lines.append("")
    for scale in SCALES:
        results = by_scale[scale]
        if not results:
            continue
        lines += [f"## Escala {scale}", ""]
        failed = {rid: r for rid, r in results.items() if not r.get("ok")}
        if failed:
            lines += ["No se pudieron construir:", ""]
            lines += [
                f"- **{rid}**: {' '.join(str(r.get('reason', '')).split())}" for rid, r in failed.items()
            ]
            lines.append("")
        for rid in registry:
            r = results.get(rid)
            md = reports_dir / scale / f"{rid}.md"
            if r is None or not r.get("ok") or not md.exists():
                continue
            lines += [
                f'<a id="{rid}-{scale}"></a>',
                "",
                _body(md.read_text(encoding="utf-8"), scale).rstrip(),
                "",
            ]
    return "\n".join(lines).rstrip() + "\n"
