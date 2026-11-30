"""What an extractor returns, and how it is written to ``reports/<scale>/<id>.{md,json,png}``.

Measured and reference values never share a column (tables use :class:`csia.core.eval.references.Report`)
nor a style (in figures, thesis values are drawn as hollow markers with a dashed line and the legend says
"memoria"). The figure is drawn with matplotlib when it is installed (``--extra dev`` or ``--extra plot``);
without it only the Markdown and JSON are written.
"""

from __future__ import annotations

import json
import math
import textwrap
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from csia.core.eval.references import Measured, ReferenceValue, Report

SCALE_BANNER = {
    "smoke": (
        "Escala **smoke**: CPU, modelos diminutos y `MockLLM`. Comprueba que la cadena funciona de punta a "
        "punta; sus valores **no son comparables** con los de la memoria."
    ),
    "dev": "Escala **dev**: 1 GPU, modelos pequeños y LLM reales con tope de gasto; comparación orientativa.",
    "paper": "Escala **paper**: los modelos, datos y presupuestos de la memoria.",
}


# Thesis series: hollow markers, never a solid line; each reference series of a panel gets its own style so
# the legend tells them apart (e.g. three ideator models in Fig. 4.6).
REFERENCE_STYLES: list[dict[str, Any]] = [
    {"linestyle": "--", "marker": "o", "color": "0.30", "hatch": "//"},
    {"linestyle": ":", "marker": "s", "color": "0.50", "hatch": "\\\\"},
    {"linestyle": "-.", "marker": "^", "color": "0.15", "hatch": "xx"},
    {"linestyle": (0, (5, 1)), "marker": "D", "color": "0.60", "hatch": ".."},
    {"linestyle": (0, (1, 1)), "marker": "v", "color": "0.40", "hatch": "++"},
]


class NotAvailable(Exception):
    """The result cannot be built from these runs (e.g. the smoke config skips the stage that feeds it)."""


@dataclass
class Series:
    label: str
    x: list[float]
    y: list[float]
    reference: bool = False  # a value published in the thesis (drawn hollow and dashed)
    source: str = ""  # citation, required for reference series
    yerr: list[tuple[float, float]] | None = None  # (low, high) CI per point, measured series only

    def __post_init__(self) -> None:
        if len(self.x) != len(self.y):
            raise ValueError(f"series {self.label!r}: {len(self.x)} x values vs {len(self.y)} y values")
        if self.reference and not self.source:
            raise ValueError(f"reference series {self.label!r} needs its thesis source")


@dataclass
class Panel:
    title: str
    xlabel: str
    ylabel: str
    series: list[Series] = field(default_factory=list)
    kind: Literal["line", "bar", "hist"] = "line"
    logx: bool = False
    logy: bool = False
    bins: int = 20  # hist only: each series' y values are the sample
    categories: list[str] | None = None  # bar only: tick label of x = 0, 1, … (e.g. the ideator models)

    def __post_init__(self) -> None:
        if self.categories is not None and self.kind != "bar":
            raise ValueError("categories only apply to bar panels")


@dataclass
class Rendered:
    """Tables and/or figure panels for one result, plus the raw numbers behind them."""

    tables: list[Report] = field(default_factory=list)
    panels: list[Panel] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)


def measured(
    value: float | None, unit: str = "", ci: tuple[float, float] | None = None, n: int | None = None
) -> Measured | None:
    """``Measured`` or ``None`` (missing / NaN values are reported as "no medido", never as 0)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return Measured(float(value), unit=unit, ci=ci, n=n)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Report):
        return {
            "title": obj.title,
            "rows": [
                {
                    "label": label,
                    "measured": None if m is None else asdict(m),
                    "reference": None if r is None else asdict(r),
                }
                for label, m, r in obj.rows
            ],
            "notes": obj.notes,
        }
    if isinstance(obj, (Panel, Series)):
        return asdict(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (Measured, ReferenceValue)):
        return asdict(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def plot(panels: list[Panel], path: Path, title: str) -> bool:
    """Draw the panels side by side; False (nothing written) when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    from matplotlib.ticker import MaxNLocator

    n = len(panels)
    ncols = n if n <= 4 else 3  # e.g. the 3×3 grids of Figs. B.3–B.5
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.0 * nrows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax, panel in zip(axes.flat, panels, strict=False):
        bar_series = [s for s in panel.series if panel.kind == "bar"]
        n_ref = 0
        for i, s in enumerate(panel.series):
            style: dict[str, Any] = {"label": s.label + (" (memoria)" if s.reference else "")}
            ref_style = REFERENCE_STYLES[n_ref % len(REFERENCE_STYLES)]
            n_ref += int(s.reference)
            if panel.kind == "hist":
                ax.hist(s.y, bins=panel.bins, alpha=0.6, **style)
            elif panel.kind == "bar":
                width = 0.8 / max(1, len(bar_series))
                xs = [j + (i - (len(bar_series) - 1) / 2) * width for j in range(len(s.y))]
                ax.bar(
                    xs,
                    s.y,
                    width=width,
                    hatch=ref_style["hatch"] if s.reference else None,
                    fill=not s.reference,
                    edgecolor=ref_style["color"] if s.reference else None,
                    **style,
                )
                labels = panel.categories or [f"{v:g}" for v in s.x]
                ax.set_xticks(range(len(labels)), labels, fontsize=8)
            else:
                if s.reference:
                    style.update(
                        linestyle=ref_style["linestyle"],
                        marker=ref_style["marker"],
                        markerfacecolor="none",
                        color=ref_style["color"],
                    )
                else:
                    style.update(marker="o")
                if s.yerr is not None:
                    lo = [y - e[0] for y, e in zip(s.y, s.yerr, strict=True)]
                    hi = [e[1] - y for y, e in zip(s.y, s.yerr, strict=True)]
                    ax.errorbar(s.x, s.y, yerr=[lo, hi], capsize=3, **style)
                else:
                    ax.plot(s.x, s.y, **style)
        ax.set_title(panel.title, fontsize=10)
        ax.set_xlabel(panel.xlabel)
        ax.set_ylabel(panel.ylabel)
        if panel.logx:
            ax.set_xscale("log")
        elif panel.kind == "line" and all(float(x).is_integer() for s in panel.series for x in s.x):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # epochs, k, … never 0.5
        if panel.logy:
            ax.set_yscale("log")
        if panel.series:
            ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    # Wrap long headings to the figure width (~11 characters per inch at this size) instead of cutting them.
    fig.suptitle(textwrap.fill(title, width=max(40, int(11 * 5.2 * ncols))), fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def write_outputs(
    rendered: Rendered,
    *,
    out_dir: Path,
    result_id: str,
    heading: str,
    source: str,
    scale: str,
    meta: dict[str, Any],
) -> dict[str, Path]:
    """Write ``<id>.md``, ``<id>.json`` and (for figures) ``<id>.png`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"md": out_dir / f"{result_id}.md", "json": out_dir / f"{result_id}.json"}
    png = out_dir / f"{result_id}.png"
    has_png = bool(rendered.panels) and plot(rendered.panels, png, heading)
    if has_png:
        paths["png"] = png
    elif png.exists():
        png.unlink()  # a stale figure from an earlier run must not survive
    lines = [f"# {heading}", "", f"Fuente: {source}.", "", SCALE_BANNER.get(scale, scale), ""]
    if has_png:
        lines += [f"![{heading}]({png.name})", ""]
    elif rendered.panels:
        lines += ["_Figura no dibujada: instala matplotlib (`uv sync --extra plot`)._", ""]
    for table in rendered.tables:
        lines += [table.to_markdown().rstrip(), ""]
    for panel in rendered.panels:
        lines += _panel_table(panel)
    if rendered.notes:
        lines += ["## Notas", "", *[f"- {n}" for n in rendered.notes], ""]
    lines += [
        "## Ejecución",
        "",
        "_`steps_seconds` es la duración de esta llamada a `csia reproduce run`; si reanudó etapas ya "
        "terminadas, no es el coste del resultado (véase el tiempo en docs/REPRODUCTION.md)._",
        "",
    ]
    for k, v in meta.items():
        if isinstance(v, list):
            lines += [f"- {k}:", *[f"  - `{item}`" for item in v]]
        elif v is not None:
            lines.append(f"- {k}: {v}")
    lines.append("")
    paths["md"].write_bytes("\n".join(lines).encode("utf-8"))  # LF on every platform
    payload = {
        "id": result_id,
        "scale": scale,
        "ok": True,
        "source": source,
        **meta,
        "tables": rendered.tables,
        "panels": rendered.panels,
        "notes": rendered.notes,
        "data": rendered.data,
    }
    paths["json"].write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=_jsonable) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return paths


def _fmt(v: float) -> str:
    return f"{v:.4g}"


def _panel_table(panel: Panel) -> list[str]:
    """The numbers behind a figure panel, measured and reference series in separate tables."""
    if panel.kind == "hist":
        lines = [f"### {panel.title}", "", "| Serie | n | media | mín. | máx. |", "|---|---|---|---|---|"]
        for s in panel.series:
            if s.y:
                mean = sum(s.y) / len(s.y)
                lines.append(
                    f"| {s.label} | {len(s.y)} | {_fmt(mean)} | {_fmt(min(s.y))} | {_fmt(max(s.y))} |"
                )
        return [*lines, ""]
    lines = [f"### {panel.title}", ""]
    for reference in (False, True):
        group = [s for s in panel.series if s.reference == reference]
        if not group:
            continue
        lines += [
            "Referencia (memoria):" if reference else "Medido:",
            "",
            f"| Serie | {panel.xlabel} | {panel.ylabel} |" + (" Fuente |" if reference else ""),
            "|---|---|---|" + ("---|" if reference else ""),
        ]
        for s in group:
            for x, y in zip(s.x, s.y, strict=True):
                lines.append(
                    f"| {s.label} | {_fmt(x)} | {_fmt(y)} |" + (f" {s.source} |" if reference else "")
                )
        lines.append("")
    return lines


def write_failure(out_dir: Path, result_id: str, scale: str, reason: str, meta: dict[str, Any]) -> Path:
    """Record that the result could not be built (the JSON has ``ok: false``; no Markdown claims numbers)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result_id}.json"
    payload = {"id": result_id, "scale": scale, "ok": False, "reason": reason, **meta}
    path.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=_jsonable) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for ext in ("md", "png"):
        stale = out_dir / f"{result_id}.{ext}"
        if stale.exists():
            stale.unlink()
    return path
