"""Extractors for §3.1, §4.4, App. B.4 and C.3 (s1 and budget forcing).

All four results read the ``reports/summary.json`` of one ``csia s1 run``:

* ``eval.results.<model>.<benchmark>.<setting>``: accuracy, bootstrap CI, ``n`` and average thinking tokens of
  one budget-forcing setting (``csia.s1.eval.run.SettingResult.summary``);
* ``eval.results.majority_vote.base.<benchmark>``: the majority-voting curve ``[{k, accuracy,
  total_output_tokens, n}]`` of the base model (Fig. 4.5b, DECISIONS D-S1-8);
* ``eval.paired_vs_s1k.<ablation>.<benchmark>``: the paired-bootstrap difference against s1K (Table B.11);
* ``select.<ablation>.n``: size of each selection.

The budget-forcing settings (cap, number of "Wait") come from the run's ``config.resolved.yaml``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from csia.core.config.loader import yaml_load
from csia.core.eval.references import Measured, Report
from csia.reproduce.extract import Context, dig, extractor, summary
from csia.reproduce.render import NotAvailable, Panel, Rendered, Series, measured

BENCHES = {"aime24": "AIME 2024", "math500": "MATH 500", "gpqa_diamond": "GPQA Diamond"}
PANEL_TITLES = {  # Fig. 4.4 panel titles (p. 59), in Spanish
    "math500": "Resolución de problemas matemáticos (MATH500)",
    "aime24": "Matemáticas de competición (AIME24)",
    "gpqa_diamond": "Ciencia de nivel doctoral (GPQA Diamond)",
}
UNFORCED = "no-forcing"  # name of the setting without budget forcing in every configs/s1/*.yaml
# Table 3.1 rows in the thesis order (L2006–L2027): label, group, references.yaml suffix, measured model.
TABLE_3_1 = [
    ("o1-preview", "solo API", "o1_preview", None),
    ("o1-mini", "solo API", "o1_mini", None),
    ("o1", "solo API", "o1", None),
    ("Qwen2.5-32B-Instruct", "pesos abiertos", "qwen25_32b_instruct", "base"),
    ("QwQ-32B", "pesos abiertos", "qwq_32b", None),
    ("r1", "pesos abiertos", "r1", None),
    ("r1-distill", "pesos abiertos", "r1_distill", None),
    ("Sky-T1", "pesos y datos abiertos", "sky_t1", None),
    ("Bespoke-32B", "pesos y datos abiertos", "bespoke_32b", None),
    ("s1-32B", "pesos y datos abiertos", "s1_32b", "s1k"),
]
N_EXAMPLES = [
    ("Bespoke-32B", "bespoke_32b"),
    ("Sky-T1", "sky_t1"),
    ("r1-distill", "r1_distill"),
    ("r1", "r1"),
]
# Table B.11 rows: pipeline ablation name → (thesis label, references.yaml suffix)
ABLATIONS = {
    "random": ("1K-random", "1k_random"),
    "diverse": ("1K-diverse", "1k_diverse"),
    "longest": ("1K-longest", "1k_longest"),
    "full": ("59K-full", "59k_full"),
}
FIGURE_METHOD = "leída de la geometría vectorial del PDF: x ±1 %, y ±0,3 pp; aproximada"


# ------------------------------------------------------------------------------------------- helpers
def _settings(run_dir: Path) -> dict[str, dict[str, Any]]:
    """``eval.settings`` of the run (name → setting), in config order; empty if the config is missing."""
    path = run_dir / "config.resolved.yaml"
    if not path.exists():
        return {}
    cfg = yaml_load(path.read_text(encoding="utf-8")) or {}
    return {s["name"]: s for s in (cfg.get("eval") or {}).get("settings") or []}


def _num(v: float, decimals: int = 0, *, sign: bool = False) -> str:
    """Spanish number for prose: decimal comma and dot as thousands separator (``5.300``, ``56,7``)."""
    text = f"{v:{'+' if sign else ''},.{decimals}f}"
    return text.replace(",", "\0").replace(".", ",").replace("\0", ".")


def _describe(name: str, setting: dict[str, Any] | None) -> str:
    """Spanish description of a budget-forcing setting."""
    if not setting:
        return name
    parts = []
    if setting.get("max_thinking_tokens"):
        parts.append(f"tope de {_num(setting['max_thinking_tokens'])} tok")
    if setting.get("min_thinking_tokens"):
        parts.append(f"mínimo de {_num(setting['min_thinking_tokens'])} tok")
    if setting.get("num_ignore"):
        parts.append(f"«Wait» ×{setting['num_ignore']}")
    return f"{name} ({', '.join(parts) if parts else 'sin forzar'})"


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not math.isnan(float(v))


def _acc(r: dict[str, Any] | None) -> Measured | None:
    """Accuracy (%) of one setting with its bootstrap CI, or ``None`` (not measured)."""
    if not r or not _finite(r.get("accuracy")):
        return None
    ci = r.get("ci")
    ci_pct = (100 * ci[0], 100 * ci[1]) if ci and all(_finite(v) for v in ci) else None
    return measured(100 * float(r["accuracy"]), "%", ci=ci_pct, n=r.get("n"))


def _results(ctx: Context) -> tuple[dict[str, Any], dict[str, Any], Path]:
    run_dir = ctx.run_dir(0)
    s = summary(run_dir)
    return s, dig(s, "eval", "results"), run_dir


def _points(bench_results: dict[str, Any]) -> list[tuple[float, float, tuple[float, float] | None, str]]:
    """(avg thinking tokens, accuracy %, CI %, setting) of every measured setting, sorted by tokens."""
    pts = []
    for name, r in bench_results.items():
        if not _finite(r.get("accuracy")) or not _finite(r.get("avg_thinking_tokens")):
            continue
        ci = r.get("ci")
        ci_pct = (100 * ci[0], 100 * ci[1]) if ci and all(_finite(v) for v in ci) else None
        pts.append((float(r["avg_thinking_tokens"]), 100 * float(r["accuracy"]), ci_pct, name))
    return sorted(pts, key=lambda p: (p[0], p[3]))


def _measured_series(label: str, pts: list[tuple[float, float, tuple[float, float] | None, str]]) -> Series:
    cis = [p[2] for p in pts]
    yerr = [c for c in cis if c is not None] if all(c is not None for c in cis) else None
    return Series(label, [p[0] for p in pts], [p[1] for p in pts], yerr=yerr)


def _ref_series(ctx: Context, prefix: str, label: str, where: str) -> Series | None:
    """Reference series from ``<prefix>/<i>/{tokens,accuracy}`` keys of references.yaml (figure points)."""
    refs = ctx.refs(prefix + "/")
    idx = sorted({int(k[len(prefix) + 1 :].split("/")[0]) for k in refs})
    if not idx:
        return None
    xs = [refs[f"{prefix}/{i}/tokens"].value for i in idx]
    ys = [refs[f"{prefix}/{i}/accuracy"].value for i in idx]
    return Series(label, xs, ys, reference=True, source=f"{where}; {FIGURE_METHOD}")


def _point_notes(bench: str, pts: list[Any], settings: dict[str, dict[str, Any]], x_unit: str) -> str:
    items = [f"{_describe(p[3], settings.get(p[3]))} → {_num(p[0])} {x_unit}, {_num(p[1], 1)} %" for p in pts]
    return f"{BENCHES[bench]}, puntos medidos: " + "; ".join(items) + "."


def _scale_note(ctx: Context) -> list[str]:
    if ctx.scale != "smoke":
        return []
    return [
        "En smoke el modelo es un Llama diminuto ajustado en CPU y el benchmark es sintético (ítems con el "
        "formato de AIME24 y GPQA Diamond, sin MATH500); los números solo validan la cadena."
    ]


# ------------------------------------------------------------------------------------------- Table 3.1
@extractor("tab3_1")
def tab3_1(ctx: Context) -> Rendered:
    s, res, run_dir = _results(ctx)
    if "s1k" not in res and "base" not in res:
        raise NotAvailable("the run evaluated neither the s1K model nor the base model (eval.models)")
    tables = []
    for bench, name in BENCHES.items():
        rep = Report(title=f"Tabla 3.1: {name} (exactitud, %)")
        for label, group, key, model in TABLE_3_1:
            m = _acc(res.get(model, {}).get(bench, {}).get(UNFORCED)) if model else None
            suffix = {"s1k": ", sin budget forcing", "base": ", modelo base"}.get(model or "", "")
            rep.add(f"{label} ({group}{suffix})", m, ctx.ref(f"{bench}/{key}"))
        tables.append(rep)
    ex = Report(title="Tabla 3.1: nº de ejemplos del ajuste de razonamiento (# ex., en miles)")
    n_sel = s.get("select", {}).get("s1k", {}).get("n")
    n_k = None if n_sel is None else n_sel / 1000  # the thesis prints "1K"
    ex.add("s1-32B: ejemplos de la selección s1K", measured(n_k, "K"), ctx.ref("n_examples/s1_32b"))
    for label, key in N_EXAMPLES:
        ex.add(label, None, ctx.ref(f"n_examples/{key}"))
    tables.append(ex)
    measured_benches = sorted({b for m in ("s1k", "base") for b in res.get(m, {})} & set(BENCHES))
    notes = [
        "Solo se miden las filas s1-32B (modelo ajustado con la selección s1K, ajuste «no-forcing») y "
        "Qwen2.5-32B-Instruct (el modelo base, evaluado igual). Las demás filas proceden de los informes "
        "respectivos (pie de la tabla, L1999–L2000) y no se miden.",
        "La memoria da otras cifras de s1-32B en la Tabla B.11 (fila s1K) y en la Fig. 4.4 (DECISIONS D-S1-10); "
        "aquí la referencia es la Tabla 3.1. Las curvas con budget forcing están en la Fig. 4.4.",
        "# ex. de o1-preview, o1-mini, o1, Qwen2.5-32B-Instruct y QwQ-32B: «N.A.» en la memoria (L2008–L2016). "
        "El pie dice que también se evalúa Gemini, pero la tabla no tiene esa fila.",
        "Benchmarks evaluados en esta ejecución: "
        + (", ".join(BENCHES[b] for b in measured_benches) or "ninguno")
        + "; el resto figura como «no medido».",
        *_scale_note(ctx),
    ]
    return Rendered(
        tables=tables,
        notes=notes,
        data={"run_dir": run_dir.as_posix(), "results": {m: res.get(m) for m in ("s1k", "base")}},
    )


# ------------------------------------------------------------------------------------------- Table B.11
@extractor("tabB_11")
def tab_b11(ctx: Context) -> Rendered:
    s, res, run_dir = _results(ctx)
    if "s1k" not in res:
        raise NotAvailable("the run did not evaluate the s1K model, the reference of Table B.11")
    diffs: dict[str, Any] = dig(s, "eval", "paired_vs_s1k")
    if not diffs:
        raise NotAvailable("no ablation was evaluated against s1K (select.ablations / eval.models)")
    settings = _settings(run_dir)
    first = next(iter(settings), UNFORCED)  # the pipeline pairs the first setting (csia.s1.pipeline)
    tables = []
    diff_notes = []
    for bench, name in BENCHES.items():
        rep = Report(title=f"Tabla B.11: {name} (exactitud, %; IC 95 % pareado de la diferencia con s1K)")
        for ab, (label, key) in ABLATIONS.items():
            rep.add(
                f"{label}: exactitud",
                _acc(res.get(ab, {}).get(bench, {}).get(first)),
                ctx.ref(f"{bench}/{key}"),
            )
            d = diffs.get(ab, {}).get(bench)
            lo, hi = (100 * d["ci"][0], 100 * d["ci"][1]) if d else (None, None)
            rep.add(
                f"{label} − s1K: extremo inferior del IC", measured(lo, "%"), ctx.ref(f"{bench}/{key}_ci_low")
            )
            rep.add(
                f"{label} − s1K: extremo superior del IC",
                measured(hi, "%"),
                ctx.ref(f"{bench}/{key}_ci_high"),
            )
            if d:
                diff_notes.append(f"{label} − s1K en {name}: {_num(100 * d['diff'], 1, sign=True)} pp")
        rep.add(
            "s1K: exactitud", _acc(res["s1k"].get(bench, {}).get(first)), ctx.ref(f"{bench}/s1k_table_b11")
        )
        tables.append(rep)
    sizes = ", ".join(
        f"{ABLATIONS[ab][0] if ab in ABLATIONS else 's1K'} {info.get('n')}"
        for ab, info in s.get("select", {}).items()
        if isinstance(info, dict)
    )
    missing = [ABLATIONS[ab][0] for ab in ABLATIONS if ab not in res]
    notes = [
        f"Exactitud en el ajuste {_describe(first, settings.get(first))}. Los IC son de la diferencia con "
        "s1K sobre las mismas preguntas: bootstrap pareado al 95 % con 10.000 remuestreos, como en el pie de "
        "la tabla (L5745–L5746).",
        "Diferencias medidas (estimación puntual): " + ("; ".join(diff_notes) or "ninguna") + ".",
        f"Tamaño de cada selección en esta ejecución: {sizes}. En la memoria, 1.000 ejemplos por selección y "
        "59K-full entrena con todo el pool (L5779–L5781); aquí, con el pool filtrado por calidad.",
        *([f"No evaluados en esta ejecución: {', '.join(missing)}."] if missing else []),
        *_scale_note(ctx),
    ]
    return Rendered(
        tables=tables,
        notes=notes,
        data={"run_dir": run_dir.as_posix(), "setting": first, "paired_vs_s1k": diffs},
    )


# ------------------------------------------------------------------------------------------- Fig. 4.4
@extractor("fig4_4")
def fig4_4(ctx: Context) -> Rendered:
    _, res, run_dir = _results(ctx)
    s1k = res.get("s1k")
    if not s1k:
        raise NotAvailable("the run did not evaluate the s1K model (eval.models)")
    settings = _settings(run_dir)
    panels, notes = [], []
    for bench in ("math500", "aime24", "gpqa_diamond"):  # thesis panel order
        panel = Panel(
            title=PANEL_TITLES[bench],
            xlabel="Tiempo de pensamiento medio (tokens)",
            ylabel="Exactitud (%)",
            logx=True,
        )
        pts = [p for p in _points(s1k.get(bench, {})) if p[0] > 0]  # log axis
        if pts:
            panel.series.append(_measured_series("s1 + budget forcing", pts))
            notes.append(_point_notes(bench, pts, settings, "tok"))
        else:
            notes.append(f"{BENCHES[bench]}: no evaluado en esta ejecución (eval.benchmarks).")
        ref = _ref_series(
            ctx, f"fig4_4/{bench}", "s1-32B", f"Fig. 4.4 (L3124, p. 59), panel {BENCHES[bench]}"
        )
        if ref is not None:
            panel.series.append(ref)
        panels.append(panel)
    if not any(not s.reference for p in panels for s in p.series):
        raise NotAvailable("the s1K model has no measured budget-forcing setting on AIME24, MATH500 or GPQA")
    notes += [
        "Cada punto medido es un ajuste de budget forcing del modelo s1K (topes máximos de pensamiento, sin "
        "forzar y supresiones del fin del pensamiento con «Wait»); barras: IC 95 % por bootstrap.",
        *_scale_note(ctx),
    ]
    return Rendered(panels=panels, notes=notes, data={"run_dir": run_dir.as_posix(), "s1k": s1k})


# ------------------------------------------------------------------------------------------- Fig. 4.5
@extractor("fig4_5")
def fig4_5(ctx: Context) -> Rendered:
    _, res, run_dir = _results(ctx)
    s1k = res.get("s1k") or {}
    settings = _settings(run_dir)
    notes: list[str] = []
    # (a) sequential scaling on AIME24
    pa = Panel(
        title="(a) Escalado secuencial con budget forcing (AIME24)",
        xlabel="Tiempo de pensamiento medio (tokens)",
        ylabel="Exactitud (%)",
        logx=True,
    )
    pts_a = [p for p in _points(s1k.get("aime24", {})) if p[0] > 0]
    if pts_a:
        pa.series.append(_measured_series("s1 + budget forcing", pts_a))
        notes.append(_point_notes("aime24", pts_a, settings, "tok"))
        waits = [r for n, r in s1k["aime24"].items() if (settings.get(n) or {}).get("num_ignore")]
        if waits and all(float(r.get("avg_ignored") or 0) == 0 for r in waits):
            capped = all(float(r.get("forced_exit_rate") or 0) >= 0.999 for r in waits)
            notes.append(
                "En esta ejecución no llegó a insertarse ningún «Wait» (supresiones medias = 0)"
                + (
                    ": todas las respuestas agotan el tope de pensamiento antes de emitir el delimitador, así "
                    "que los ajustes wait-N equivalen a «sin forzar»."
                    if capped
                    else "."
                )
            )
    ref_a = _ref_series(ctx, "fig4_5a/budget_forcing", "s1-32B", "Fig. 4.5a (L3172, p. 60)")
    if ref_a is not None:
        pa.series.append(ref_a)
    # (b) parallel scaling on GPQA Diamond: x = output tokens summed over all questions
    pb = Panel(
        title="(b) Escalado paralelo con voto mayoritario (GPQA Diamond)",
        xlabel="Tokens de salida (suma sobre todas las preguntas)",
        ylabel="Exactitud (%)",
        logx=True,
    )
    gpqa = s1k.get("gpqa_diamond", {})
    pts_b = [(x * int(gpqa[name]["n"]), acc, ci, name) for x, acc, ci, name in _points(gpqa) if x > 0]
    if pts_b:
        pb.series.append(_measured_series("s1 + budget forcing", pts_b))
    curve = res.get("majority_vote", {}).get("base", {}).get("gpqa_diamond") or []
    curve = [row for row in curve if _finite(row.get("accuracy")) and row.get("total_output_tokens")]
    if curve:
        pb.series.append(
            Series(
                "modelo base + voto mayoritario",
                [float(row["total_output_tokens"]) for row in curve],
                [100 * float(row["accuracy"]) for row in curve],
            )
        )
        notes.append(
            "GPQA Diamond, voto mayoritario medido: "
            + "; ".join(
                f"k = {row['k']} → {_num(row['total_output_tokens'])} tok, {_num(100 * row['accuracy'], 1)} %"
                for row in curve
            )
            + "."
        )
    else:
        notes.append("Voto mayoritario no ejecutado en esta ejecución (eval.majority.enabled o benchmarks).")
    for series, label in (
        ("budget_forcing", "s1-32B + budget forcing"),
        ("majority_voting", "Qwen2.5-32B-Instruct, voto"),
    ):
        ref = _ref_series(ctx, f"fig4_5b/{series}", label, "Fig. 4.5b (L3172, p. 60)")
        if ref is not None:
            pb.series.append(ref)
    if not pts_a and not pts_b and not curve:
        raise NotAvailable("no budget-forcing setting on AIME24/GPQA and no majority-voting curve in the run")
    if pts_b:
        notes.append(_point_notes("gpqa_diamond", pts_b, settings, "tok en total"))
    notes += [
        "(a) Los tres puntos más a la derecha de la memoria suprimen el fin del pensamiento 2, 4 y 6 veces "
        "añadiendo «Wait» (L3173–L3174); aquí son los ajustes wait-N. El texto dice que budget forcing lleva "
        "AIME24 del 50 % al 57 % (L3196–L3197) y que se aplana a las seis supresiones (L3186–L3187).",
        "(b) x de budget forcing = tokens de pensamiento medios × nº de preguntas, como en la memoria (sus tres "
        "puntos son los de la Fig. 4.4 × 198); x del voto mayoritario = tokens de salida de las k muestras "
        "sumados sobre las preguntas. El voto se hace con el modelo base a temperatura 1 (DECISIONS D-S1-8).",
        "(b) Según el pie (L3175–L3176) los seis puntos de voto de la memoria son k = 2, 4, …, 64, aunque su "
        "espaciado en x es 1:4:8:16:32:64 (docs/verification/s1.md).",
        *_scale_note(ctx),
    ]
    return Rendered(
        panels=[pa, pb],
        notes=notes,
        data={"run_dir": run_dir.as_posix(), "s1k": s1k, "majority_vote": curve},
    )
