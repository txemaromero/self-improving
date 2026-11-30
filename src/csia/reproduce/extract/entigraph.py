"""Extractors for Chapter 2 and App. A (EntiGraph).

What each step leaves behind (``csia.entigraph.pipeline`` and ``csia.entigraph.scale``):

* ``entigraph run`` → ``reports/summary.json`` with ``qa.<model>`` (accuracy, bootstrap CI, parse-error rates),
  ``rag.<model>``, ``summarization``, ``lexical`` and ``synth``;
* ``entigraph synth`` → ``stages/synth/doc_stats.jsonl``: per-article raw tokens, extracted entities and
  EntiGraph tokens (Fig. A.1);
* ``entigraph scale`` → ``scale.json`` in the parent run directory: one row per grid size (accuracy and CI of
  the ``cpt`` model, tokens actually subsampled) and the mixture-of-exponentials fit; each grid point is a full
  run under ``<run.name>/scale-<n>`` with its own ``summary.json``.

Labels come from each step's config (``synth.method``, ``llm.model``), so a figure names its arms by what ran.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from csia.core.eval.references import Measured, ReferenceValue, Report
from csia.reproduce.extract import Context, dig, extractor, read_json, summary
from csia.reproduce.render import NotAvailable, Panel, Rendered, Series, measured

if TYPE_CHECKING:
    from csia.entigraph.config import EntiGraphRunConfig

TOKENS_M = "Tokens sintéticos (millones)"
QUALITY_ACC = "Precisión en QuALITY QA (%)"
METHOD = {
    "entigraph": "EntiGraph",
    "existing": "EntiGraph",
    "released": "EntiGraph",
    "rephrase": "Rephrase",
    "qa_sft": "QA SFT",
    "raw": "Raw",
}
GENERATOR = {"gpt-4-turbo": "GPT-4-Turbo", "meta-llama/Llama-3.1-8B-Instruct": "Llama 3.1 8B Instruct"}
LENGTHS = {"short": "corto", "long": "largo"}
CURVE_POINTS = 20  # samples of a fitted curve (each one is also listed in the report)
# §2.5.3 (L1644-1646): Fig. 2.5 starts "from token counts where parsing error rates fall below 5%"
PARSE_LIMIT = 0.05
TOKENS_NOTE = (
    "Eje x: tamaño de la submuestra en tokens estimados (~4 caracteres por token, "
    "`csia.core.llm.estimate_tokens`), en millones."
)


# --------------------------------------------------------------------------- helpers
def _num(x: float, digits: int = 3) -> str:
    """Spanish decimal comma for prose and labels."""
    return f"{x:.{digits}g}".replace(".", ",")


def _pct(v: float) -> str:
    return f"{v:.2f}".replace(".", ",") + " %"


def _config(ctx: Context, i: int) -> EntiGraphRunConfig:
    from csia.core.config import load_config
    from csia.entigraph.config import EntiGraphRunConfig

    step = ctx.steps[i]
    if step.config is None:
        raise NotAvailable(f"step {step.shell()} has no --config")
    return load_config(ctx.cwd / step.config, EntiGraphRunConfig, step.overrides)


def _method(cfg: EntiGraphRunConfig) -> str:
    return METHOD.get(cfg.synth.method, cfg.synth.method)


def _generator(cfg: EntiGraphRunConfig) -> str:
    return "MockLLM" if cfg.llm.backend == "mock" else GENERATOR.get(cfg.llm.model, cfg.llm.model)


@dataclass
class Point:
    """One evaluated model: synthetic tokens (millions), accuracy and 95 % CI (%), parse-error rate."""

    tokens_m: float
    accuracy: float
    ci: tuple[float, float] | None
    parse_error_rate: float | None
    n: int | None

    def as_measured(self) -> Measured | None:
        return measured(self.accuracy, "%", ci=self.ci, n=self.n)


def _qa_point(qa: dict[str, Any], tokens: float) -> Point:
    ci = None
    if qa.get("ci_low") is not None and qa.get("ci_high") is not None:
        ci = (100 * float(qa["ci_low"]), 100 * float(qa["ci_high"]))
    return Point(
        tokens / 1e6, 100 * float(qa["accuracy"]), ci, qa.get("parse_error_rate"), qa.get("n_questions")
    )


def _abs(ctx: Context, path: Path) -> Path:
    return path if path.is_absolute() else ctx.cwd / path


def _scale_points(ctx: Context, i: int, *, x: str = "used") -> list[Point]:
    """Completed grid points of the ``entigraph scale`` step ``i`` (``scale.json`` + each point's summary).

    ``x="used"`` places a point at the tokens actually subsampled (fewer than the grid size when the corpus
    runs out); ``x="grid"`` at the grid size, as the mixture-of-exponentials fit of ``entigraph scale`` does.
    """
    from csia.entigraph.scale import scale_run_dir

    cfg = _config(ctx, i)
    data = read_json(ctx.run_dir(i) / "scale.json")
    points = []
    for row in dig(data, "rows"):
        if row.get("status") != "ok" or row.get("accuracy") is None:
            continue
        n = float(row["tokens"])
        used = row.get("synthetic_tokens_used")
        tokens = min(n, float(used)) if (x == "used" and used) else n
        qa = dig(summary(_abs(ctx, scale_run_dir(cfg, int(row["tokens"])))), "qa", "cpt")
        points.append(_qa_point(qa, tokens))
    if not points:
        raise NotAvailable(f"`{ctx.steps[i].shell()}`: scale.json has no completed grid point")
    return sorted(points, key=lambda p: p.tokens_m)


def _series(label: str, points: Sequence[Point]) -> Series:
    cis = [p.ci for p in points]
    yerr = None if any(c is None for c in cis) else [c for c in cis if c is not None]
    return Series(label, [p.tokens_m for p in points], [p.accuracy for p in points], yerr=yerr)


def _hline(label: str, value: float, x0: float, x1: float, ref: ReferenceValue | None = None) -> Series:
    """A horizontal line (a single model) across the x range: thesis value if ``ref`` is given."""
    if ref is not None:
        return Series(
            f"{label} ({_pct(ref.value)})", [x0, x1], [ref.value] * 2, reference=True, source=ref.source
        )
    return Series(f"{label} ({_pct(value)})", [x0, x1], [value] * 2)


def _x_range(points: Sequence[Point], extra: Sequence[float] = ()) -> tuple[float, float]:
    xs = [p.tokens_m for p in points if p.tokens_m > 0] + [x for x in extra if x > 0]
    return (min(xs), max(xs)) if xs else (0.1, 455.0)


def _parse_note(label: str, points: Sequence[Point]) -> str | None:
    rates = [p.parse_error_rate for p in points if p.parse_error_rate is not None]
    if not rates:
        return None
    lo, hi = min(rates), max(rates)
    span = _num(lo) if lo == hi else f"entre {_num(lo)} y {_num(hi)}"
    return f"{label}: tasa de muestras sin respuesta válida {span} ({len(points)} modelos)."


def _with_plan_notes(fn: Callable[[Context], Rendered]) -> Callable[[Context], Rendered]:
    """Append the notes of the scale's plan (registry) so the report carries its own caveats."""

    @functools.wraps(fn)
    def wrapper(ctx: Context) -> Rendered:
        out = fn(ctx)
        plan = ctx.spec.scales.get(ctx.scale)  # type: ignore[call-overload]
        if plan is not None and plan.notes:
            out.notes.append(f"Plan {ctx.scale}: {plan.notes}")
        return out

    return wrapper


def _largest(points: Sequence[Point]) -> Point:
    return max(points, key=lambda p: p.tokens_m)


def _scale_arms(ctx: Context, label: Any) -> list[tuple[str, EntiGraphRunConfig, list[Point]]]:
    """``(label(cfg), cfg, points)`` for every ``entigraph scale`` step, in step order."""
    arms = []
    for i, st in enumerate(ctx.steps):
        if st.argv[1] == "scale":
            cfg = _config(ctx, i)
            arms.append((label(cfg), cfg, _scale_points(ctx, i)))
    return arms


def _scaling_figure(
    ctx: Context,
    arms: list[tuple[str, EntiGraphRunConfig, list[Point]]],
    *,
    title: str,
    hlines: Sequence[tuple[str, str]],
    ref_points: Sequence[tuple[str, str, float]],
    ylabel: str = QUALITY_ACC,
) -> tuple[Panel, list[str]]:
    """Accuracy vs synthetic tokens: one measured series per arm, thesis lines (``(label, key)``) and thesis
    points (``(label, key, tokens_m)``)."""
    panel = Panel(title=title, xlabel=TOKENS_M, ylabel=ylabel, logx=True)
    notes = []
    for label, _, points in arms:
        panel.series.append(_series(label, points))
        note = _parse_note(label, points)
        if note:
            notes.append(note)
    all_points = [p for _, _, pts in arms for p in pts]
    x0, x1 = _x_range(all_points, [x for _, _, x in ref_points])
    for label, key in hlines:
        panel.series.append(_hline(label, 0.0, x0, x1, ctx.ref(key)))
    for label, key, x in ref_points:
        ref = ctx.ref(key)
        panel.series.append(
            Series(f"{label} ({_pct(ref.value)})", [x], [ref.value], reference=True, source=ref.source)
        )
    return panel, notes


# --------------------------------------------------------------------------- Fig. 2.2
@extractor("fig2_2")
@_with_plan_notes
def fig2_2(ctx: Context) -> Rendered:
    arms = _scale_arms(ctx, lambda cfg: f"{_method(cfg)} CPT")
    if not arms:
        raise NotAvailable("fig2_2 needs at least one `entigraph scale` step")
    raw_qa: dict[str, Any] = {}
    for i, st in enumerate(ctx.steps):
        if st.argv[1] == "run":
            raw_qa = dig(summary(ctx.run_dir(i)), "qa")
    panel, notes = _scaling_figure(
        ctx,
        arms,
        title="QuALITY QA frente a tokens sintéticos",
        hlines=[
            ("GPT-4 libro cerrado", "quality_qa/gpt4_closed_book"),
            ("GPT-3.5 libro cerrado", "quality_qa/gpt35_closed_book"),
            ("Llama 3 8B Base", "quality_qa/llama3_8b_base"),
            ("Raw CPT", "quality_qa/raw_cpt"),
        ],
        ref_points=[("EntiGraph CPT, 455M", "quality_qa/entigraph_cpt_455m", 455.0)],
    )
    x0, x1 = _x_range([p for _, _, pts in arms for p in pts], [455.0])
    base = _qa_point(raw_qa["base"], 0) if "base" in raw_qa else None
    raw = _qa_point(raw_qa["cpt"], 0) if "cpt" in raw_qa else None
    for label, point in (("Raw CPT", raw), ("Modelo base", base)):
        if point is not None:
            panel.series.append(_hline(label, point.accuracy, x0, x1))
    table = Report(title="Precisión en QuALITY QA (libro cerrado)")
    table.add(
        "Modelo base (en la memoria: Llama 3 8B Base)",
        None if base is None else base.as_measured(),
        ctx.ref("quality_qa/llama3_8b_base"),
    )
    table.add("Raw CPT", None if raw is None else raw.as_measured(), ctx.ref("quality_qa/raw_cpt"))
    for label, cfg, points in arms:
        top = _largest(points)
        ref = ctx.ref("quality_qa/entigraph_cpt_455m") if cfg.synth.method == "entigraph" else None
        table.add(
            f"{label}, mayor punto de la rejilla ({_num(top.tokens_m)} M tokens)", top.as_measured(), ref
        )
    table.add("GPT-3.5 libro cerrado", None, ctx.ref("quality_qa/gpt35_closed_book"))
    table.add("GPT-4 libro cerrado", None, ctx.ref("quality_qa/gpt4_closed_book"))
    table.notes.append("La referencia de EntiGraph CPT es la de 455M tokens (L1409).")
    notes += [
        TOKENS_NOTE,
        "Las rectas medidas (Raw CPT y modelo base) vienen de la ejecución de Raw CPT; GPT-3.5 y GPT-4 no se "
        "evalúan.",
        "La curva de Rephrase CPT de la memoria no tiene valores en el texto: no se dibuja como referencia.",
    ]
    return Rendered(
        tables=[table],
        panels=[panel],
        notes=notes,
        data={"arms": {label: [asdict(p) for p in pts] for label, _, pts in arms}, "raw_run_qa": raw_qa},
    )


# --------------------------------------------------------------------------- Fig. 2.3
def _ratio(v: dict[str, Any]) -> Measured | None:
    if not v.get("n_articles"):
        return None
    ci = (float(v["ci"][0]), float(v["ci"][1])) if v.get("ci") else None
    return measured(v.get("value"), ci=ci, n=v["n_articles"])


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


@extractor("fig2_3")
@_with_plan_notes
def fig2_3(ctx: Context) -> Rendered:
    panel = Panel(
        title="Resúmenes de libro cerrado",
        xlabel="Afirmaciones salientes / humano",
        ylabel="Afirmaciones falsas / humano",
    )
    table = Report(title="Afirmaciones de los resúmenes, relativas al resumen humano (= 1)")
    notes: list[str] = []
    data: dict[str, Any] = {}
    for i in range(len(ctx.steps)):
        cfg = _config(ctx, i)
        name = f"{_method(cfg)} Instruct"
        summ = dig(summary(ctx.run_dir(i)), "summarization")
        if not summ.get("enabled"):
            raise NotAvailable(f"`{ctx.steps[i].shell()}`: eval.summarization is disabled")
        by_length = dig(summ, "summarization", "by_length")
        data[name] = by_length
        xs, ys = [], []
        for length, length_es in LENGTHS.items():
            if length not in by_length:
                continue
            m = by_length[length]
            for metric, metric_es in (("salient", "salientes"), ("false", "falsas")):
                key = f"summary/entigraph_{length}_{metric}"
                ref = ctx.ref(key) if cfg.synth.method == "entigraph" else None
                table.add(
                    f"{name}, {length_es}: afirmaciones {metric_es}", _ratio(m[f"{metric}_claims"]), ref
                )
            sal, fal = m["salient_claims"].get("value"), m["false_claims"].get("value")
            if _finite(sal) and _finite(fal):
                xs.append(float(sal))
                ys.append(float(fal))
            else:
                notes.append(
                    f"{name}, resumen {length_es}: cociente indefinido (ningún artículo con recuento humano "
                    "> 0); el punto no se dibuja."
                )
        if xs:
            panel.series.append(Series(name, xs, ys))
        if summ.get("human") == "fixture":
            notes.append(f"{name}: el resumen «humano» es un sustituto de prueba (primer párrafo).")
    refs = [ctx.ref(f"summary/entigraph_{length}_{m}") for length in LENGTHS for m in ("salient", "false")]
    panel.series.append(
        Series(
            "EntiGraph Instruct (corto → largo)",
            [refs[0].value, refs[2].value],
            [refs[1].value, refs[3].value],
            reference=True,
            source=refs[0].source,
        )
    )
    panel.series.append(
        Series(
            "Resumen humano",
            [1.0],
            [1.0],
            reference=True,
            source="Fig. 2.3: recuentos normalizados por los del resumen humano (L1473–1474, L1489–1490)",
        )
    )
    notes += [
        "Las referencias de EntiGraph Instruct están leídas de la figura (aproximadas). Los puntos de Raw "
        "Instruct, GPT-3.5 y GPT-4 de la figura no están transcritos.",
        "Cada serie une el resumen corto con el largo.",
    ]
    return Rendered(tables=[table], panels=[panel], notes=notes, data=data)


# --------------------------------------------------------------------------- Fig. 2.4
@extractor("fig2_4")
@_with_plan_notes
def fig2_4(ctx: Context) -> Rendered:
    arms = _scale_arms(ctx, lambda cfg: f"{_method(cfg)} con {_generator(cfg)}")
    if not arms:
        raise NotAvailable("fig2_4 needs `entigraph scale` steps")
    panel, notes = _scaling_figure(
        ctx,
        arms,
        title="Generador fuerte frente a débil",
        hlines=[
            ("GPT-4 libro cerrado", "quality_qa/gpt4_closed_book"),
            ("Llama 3 8B Base", "quality_qa/llama3_8b_base"),
        ],
        ref_points=[("EntiGraph con GPT-4-Turbo, 455M", "quality_qa/entigraph_cpt_455m", 455.0)],
    )
    table = Report(title="Mayor punto de cada rejilla")
    for label, cfg, points in arms:
        top = _largest(points)
        is_main = cfg.synth.method == "entigraph" and cfg.llm.model == "gpt-4-turbo"
        ref = ctx.ref("quality_qa/entigraph_cpt_455m") if is_main else None
        table.add(f"{label} ({_num(top.tokens_m)} M tokens)", top.as_measured(), ref)
    table.add("Llama 3 8B Base", None, ctx.ref("quality_qa/llama3_8b_base"))
    table.add("GPT-4 libro cerrado", None, ctx.ref("quality_qa/gpt4_closed_book"))
    generators = {_generator(cfg) for _, cfg, _ in arms}
    if len(generators) < 2:
        notes.append(
            f"Todos los brazos usan el mismo generador ({', '.join(sorted(generators))}): esta ejecución no "
            "compara generadores."
        )
    notes += [
        TOKENS_NOTE,
        "La memoria no da cifras de las curvas con Llama 3.1 8B Instruct: con 334M tokens, EntiGraph supera a "
        "GPT-4 de libro cerrado (L1558–1559).",
    ]
    data = {label: [asdict(p) for p in pts] for label, _, pts in arms}
    return Rendered(tables=[table], panels=[panel], notes=notes, data={"arms": data})


# --------------------------------------------------------------------------- Fig. 2.5
@extractor("fig2_5")
@_with_plan_notes
def fig2_5(ctx: Context) -> Rendered:
    entigraph: list[Point] = []
    rephrase: list[tuple[str, Point]] = []
    for i, st in enumerate(ctx.steps):
        cfg = _config(ctx, i)
        if cfg.eval.task != "coursera":
            raise NotAvailable(
                f"`{st.shell()}` does not evaluate Coursera Exam QA (eval.task={cfg.eval.task})"
            )
        if st.argv[1] == "scale":
            entigraph += _scale_points(ctx, i)
        else:
            s = summary(ctx.run_dir(i))
            tokens = float(dig(s, "synth", "synthetic_tokens"))
            rephrase.append((f"{_method(cfg)} con {_generator(cfg)}", _qa_point(dig(s, "qa", "cpt"), tokens)))
    if not entigraph:
        raise NotAvailable("fig2_5 needs an `entigraph scale` step on Coursera")
    ylabel = "Precisión en Coursera Exam QA (%)"
    panel = Panel(title="Coursera Exam QA", xlabel=TOKENS_M, ylabel=ylabel, logx=True)
    ok = [p for p in entigraph if p.parse_error_rate is not None and p.parse_error_rate < PARSE_LIMIT]
    bad = [p for p in entigraph if p not in ok]
    if ok:
        panel.series.append(_series("EntiGraph CPT", ok))
    if bad:
        panel.series.append(
            _series("EntiGraph CPT (≥ 5 % sin respuesta válida; la memoria no los dibuja)", bad)
        )
    for label, p in rephrase:
        panel.series.append(_series(label, [p]))
    x0, x1 = _x_range([*entigraph, *(p for _, p in rephrase)], [32.0])
    base_ref, top_ref = ctx.ref("coursera/llama3_8b_base"), ctx.ref("coursera/entigraph_cpt_32m")
    panel.series.append(_hline("Llama 3 8B Base", 0.0, x0, x1, base_ref))
    panel.series.append(
        Series(
            f"EntiGraph CPT, 32M ({_pct(top_ref.value)})",
            [32.0],
            [top_ref.value],
            reference=True,
            source=top_ref.source,
        )
    )
    table = Report(title="Coursera Exam QA (libro cerrado)")
    table.add("Llama 3 8B Base", None, base_ref)
    top = _largest(entigraph)
    table.add(
        f"EntiGraph CPT, mayor punto de la rejilla ({_num(top.tokens_m)} M tokens)",
        top.as_measured(),
        top_ref,
    )
    for label, p in rephrase:
        table.add(f"{label} ({_num(p.tokens_m)} M tokens)", p.as_measured(), None)
    table.notes.append("La referencia de EntiGraph CPT es la de 32M tokens (L1671–1672).")
    notes = [
        f"Criterio de la memoria (L1644–1650): solo se dibujan los modelos con menos del {100 * PARSE_LIMIT:g} % "
        f"de muestras sin respuesta válida; aquí cumplen {len(ok)} de {len(entigraph)} puntos de EntiGraph.",
        *(n for n in (_parse_note("EntiGraph CPT", entigraph),) if n),
        *(
            f"{label}: tasa de muestras sin respuesta válida {_num(p.parse_error_rate)}."
            for label, p in rephrase
            if p.parse_error_rate is not None
        ),
        TOKENS_NOTE,
    ]
    data = {"entigraph": [asdict(p) for p in entigraph], "rephrase": {k: asdict(p) for k, p in rephrase}}
    return Rendered(tables=[table], panels=[panel], notes=notes, data=data)


# --------------------------------------------------------------------------- Fig. 2.6
@extractor("fig2_6")
@_with_plan_notes
def fig2_6(ctx: Context) -> Rendered:
    from csia.entigraph.theory import THESIS_FIT, THESIS_FIT_SOURCE, THESIS_MAX_TOKENS_M, MixtureExpParams

    i = next((i for i, st in enumerate(ctx.steps) if st.argv[1] == "scale"), None)
    if i is None:
        raise NotAvailable("fig2_6 needs an `entigraph scale` step")
    data = read_json(ctx.run_dir(i) / "scale.json")
    fit = dig(data, "mixture_exp_fit")
    if not isinstance(fit, dict):
        raise NotAvailable(f"scale.json: mixture-of-exponentials {fit}")
    points = _scale_points(ctx, i, x="grid")  # the fit uses the grid sizes (csia entigraph scale)
    params = MixtureExpParams(a=float(fit["a"]), b=tuple(fit["b"]), r=tuple(fit["r"]))
    xs = [p.tokens_m for p in points if p.tokens_m > 0]
    grid = np.geomspace(min(xs), max(xs), CURVE_POINTS)
    thesis_grid = np.geomspace(0.1, THESIS_MAX_TOKENS_M, CURVE_POINTS)  # Fig. 2.6: 10⁻¹ to 455M (L1827)
    panel = Panel(title="Ajuste de mezcla de exponenciales", xlabel=TOKENS_M, ylabel=QUALITY_ACC, logx=True)
    panel.series += [
        Series("EntiGraph CPT (puntos medidos)", xs, [p.accuracy for p in points if p.tokens_m > 0]),
        Series("Ajuste a los puntos medidos", grid.tolist(), params.predict(grid).tolist()),
        Series(
            "Ajuste publicado (Ap. A.5.1)",
            thesis_grid.tolist(),
            THESIS_FIT.predict(thesis_grid).tolist(),
            reference=True,
            source=THESIS_FIT_SOURCE,
        ),
    ]
    table = Report(title="Parámetros de y(x) = a − b₁·r₁ˣ − b₂·r₂ˣ − b₃·r₃ˣ (x en millones de tokens)")

    def thesis(name: str, value: float) -> ReferenceValue:
        return ReferenceValue(key=f"fit/{name}", value=value, source=THESIS_FIT_SOURCE)

    table.add("a", measured(params.a), thesis("a", THESIS_FIT.a))
    for k in range(params.n_terms):
        table.add(f"b{k + 1}", measured(params.b[k]), thesis(f"b{k + 1}", THESIS_FIT.b[k]))
    for k in range(params.n_terms):
        table.add(f"r{k + 1}", measured(params.r[k]), thesis(f"r{k + 1}", THESIS_FIT.r[k]))
    table.add("RMSE del ajuste (puntos %)", measured(fit.get("rmse")), None)
    table.add("puntos ajustados", measured(len(points)), None)
    notes = [
        "El ajuste es el de `csia entigraph scale` (tres términos, mínimos cuadrados no lineales con SciPy; "
        "arranques y cotas propios, ver `csia.entigraph.theory.mixture_exp_fit`).",
        "La curva de referencia es la fórmula publicada (L4507), dibujada de 0,1 a 455 M tokens; la memoria no "
        "da los puntos de la figura.",
    ]
    if len({round(p.accuracy, 9) for p in points}) == 1:
        notes.append(
            f"Todos los puntos medidos valen {_pct(points[0].accuracy)}: el ajuste es degenerado y sus "
            "parámetros no significan nada."
        )
    return Rendered(
        tables=[table], panels=[panel], notes=notes, data={"fit": fit, "points": [asdict(p) for p in points]}
    )


# --------------------------------------------------------------------------- Table 2.3
@extractor("tab2_3")
@_with_plan_notes
def tab2_3(ctx: Context) -> Rendered:
    table = Report(title="Solapamiento de n-gramas de tokens con el documento fuente (%)")
    data = {}
    for i in range(len(ctx.steps)):
        cfg = _config(ctx, i)
        lexical = summary(ctx.run_dir(i)).get("lexical") or {}
        if not lexical:
            raise NotAvailable(
                f"`{ctx.steps[i].shell()}`: no lexical overlap in summary.json (analysis.lexical)"
            )
        name = _method(cfg)
        key = "entigraph" if name == "EntiGraph" else cfg.synth.method
        data[name] = lexical
        for n in cfg.analysis.lexical_ns:
            ref_key = f"lexical/{key}_n{n}"
            ref = ctx.ref(ref_key) if ref_key in ctx.refs("lexical/") else None
            table.add(f"{name}, n = {n}", measured(lexical.get(str(n)), "%"), ref)
    notes = [
        "Recuento de §2.5.2 (L1600–1606): n-gramas del texto sintético de cada artículo presentes en el "
        "artículo, sumados y divididos por los tokens sintéticos, sobre 100 artículos al azar.",
        "La memoria tokeniza con Llama 3.1; cada escala usa el tokenizador de su config.",
    ]
    return Rendered(tables=[table], notes=notes, data=data)


# --------------------------------------------------------------------------- Table 2.4
@extractor("tab2_4")
@_with_plan_notes
def tab2_4(ctx: Context) -> Rendered:
    rag = summary(ctx.run_dir(0)).get("rag") or {}
    if not rag:
        raise NotAvailable("summary.json has no RAG results (eval.rag.enabled is false)")
    table = Report(title="QuALITY QA con RAG (test)")
    notes = []
    rows = [  # model, thesis row, short name, accuracy and Recall@8 reference keys
        ("cpt", "EntiGraph CPT + RAG", "EntiGraph CPT", "entigraph_cpt"),
        ("base", "Modelo base + RAG (en la memoria: Llama 3 8B Base)", "el modelo base", "llama3_base"),
    ]
    for model, label, _, key in rows:
        acc_ref, rec_ref = ctx.ref(f"rag/{key}_rag_acc"), ctx.ref(f"rag/{key}_rag_recall8")
        r = rag.get(model)
        if r is None:
            table.add(f"{label}: precisión", None, acc_ref)
            table.add(f"{label}: Recall@8", None, rec_ref)
            continue
        table.add(f"{label}: precisión", _qa_point(dig(r, "test"), 0).as_measured(), acc_ref)
        rec = r.get("recall_at_8")
        table.add(f"{label}: Recall@8", None if rec is None else measured(100 * rec, "%"), rec_ref)
        best = ", ".join(f"{k} = {v}" for k, v in (r.get("best") or {}).items())
        notes.append(f"{label}: mejor configuración en validación: {best}.")
    for name, key in (("GPT-4", "gpt4"), ("GPT-3.5", "gpt35")):
        table.add(f"{name} + Oracle RAG: precisión", None, ctx.ref(f"rag/{key}_oracle_acc"))
        table.add(f"{name} + Oracle RAG: Recall@8", None, ctx.ref(f"rag/{key}_oracle_recall8"))
    for model, _, short, _ in rows:
        oracle = (rag.get(model) or {}).get("oracle")
        if oracle:
            label = f"Oracle RAG con {short} (no está en la memoria)"
            table.add(label, _qa_point(oracle["test"], 0).as_measured())
    notes += [
        "Recall@8: proporción de preguntas cuyo artículo aparece entre los 8 primeros fragmentos reordenados "
        "(L1684–1685). GPT-4 y GPT-3.5 no se evalúan.",
    ]
    return Rendered(tables=[table], notes=notes, data={"rag": rag})


# --------------------------------------------------------------------------- Fig. A.1
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise NotAvailable(f"{path.as_posix()} not found (synth.method must be entigraph)")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@extractor("figA_1")
@_with_plan_notes
def fig_a1(ctx: Context) -> Rendered:
    docs = _read_jsonl(ctx.run_dir(0) / "stages" / "synth" / "doc_stats.jsonl")
    ok = [d for d in docs if not d.get("failed")]
    if not ok:
        raise NotAvailable("doc_stats.jsonl has no successfully synthesised article")
    raw = [d["raw_tokens"] for d in docs]
    ents = [d["n_entities"] for d in ok]
    syn = [d["synthetic_tokens"] for d in ok]
    panels = [
        Panel(
            "(a) Tokens del artículo",
            "Tokens (K)",
            "Frecuencia",
            [Series("artículos", [0.0] * len(raw), [t / 1e3 for t in raw])],
            kind="hist",
        ),
        Panel(
            "(b) Entidades extraídas",
            "Entidades",
            "Frecuencia",
            [Series("artículos", [0.0] * len(ents), [float(e) for e in ents])],
            kind="hist",
        ),
        Panel(
            "(c) Tokens de EntiGraph por libro",
            "Tokens (K)",
            "Frecuencia",
            [Series("artículos", [0.0] * len(syn), [t / 1e3 for t in syn])],
            kind="hist",
        ),
    ]
    table = Report(title="Resumen de los corpus Raw y EntiGraph")
    table.add("artículos", measured(len(docs)), ctx.ref("quality/n_articles"))
    table.add(
        "tokens por artículo (media)",
        measured(float(np.mean(raw)), " tokens"),
        ctx.ref("quality/raw_tokens_mean"),
    )
    table.add(
        "tokens del corpus Raw", measured(sum(raw) / 1e6, "M tokens"), ctx.ref("quality/raw_tokens_total_m")
    )
    table.add(
        "tokens del corpus EntiGraph",
        measured(sum(syn) / 1e6, "M tokens"),
        ctx.ref("quality/entigraph_tokens_total_m"),
    )
    table.add("entidades por artículo (media)", measured(float(np.mean(ents))), None)
    table.add("artículos sin síntesis (fallos)", measured(len(docs) - len(ok)), None)
    notes = [
        "Tokens estimados (~4 caracteres por token, `csia.core.llm.estimate_tokens`), no del tokenizador de "
        "Llama; la memoria no da los valores de los histogramas.",
    ]
    return Rendered(tables=[table], panels=panels, notes=notes, data={"doc_stats": docs})


# --------------------------------------------------------------------------- Fig. A.2
@extractor("figA_2")
@_with_plan_notes
def fig_a2(ctx: Context) -> Rendered:
    arms = _scale_arms(ctx, lambda cfg: "QA SFT" if cfg.synth.method == "qa_sft" else f"{_method(cfg)} CPT")
    if not arms:
        raise NotAvailable("figA_2 needs `entigraph scale` steps")
    panel, notes = _scaling_figure(
        ctx,
        arms,
        title="EntiGraph CPT, Rephrase CPT y QA SFT",
        hlines=[],
        ref_points=[("EntiGraph CPT, 455M", "quality_qa/entigraph_cpt_455m", 455.0)],
    )
    table = Report(title="Mayor punto de cada rejilla")
    for label, cfg, points in arms:
        top = _largest(points)
        ref = ctx.ref("quality_qa/entigraph_cpt_455m") if cfg.synth.method == "entigraph" else None
        table.add(f"{label} ({_num(top.tokens_m)} M tokens)", top.as_measured(), ref)
    table.notes.append("La referencia de EntiGraph CPT es la de 455M tokens (L1409).")
    notes += [
        TOKENS_NOTE,
        "La memoria no da cifras de las curvas de Rephrase CPT y QA SFT; generar los 28M tokens de QA SFT costó "
        "más de $5K (L4070–4073).",
    ]
    data = {label: [asdict(p) for p in pts] for label, _, pts in arms}
    return Rendered(tables=[table], panels=[panel], notes=notes, data={"arms": data})


# --------------------------------------------------------------------------- Fig. A.3
@extractor("figA_3")
def fig_a3(ctx: Context) -> Rendered:
    from csia.entigraph.theory import FIG_A3_DIGITISED

    runs = {v: read_json(ctx.work / f"toy_{v}.json") for v in ("M0", "current")}
    source = "Fig. A.3 (p. 88), digitalizada de la figura vectorial (±0,003; aproximada)"
    panel = Panel(title="Acc(M_t), V = 100, p = 0,03", xlabel="t (pasos)", ylabel="Acc(M_t)", logx=True)
    for variant, run in runs.items():
        pts = [(float(t), y) for t, y in zip(run["t"], run["mean"], strict=True) if t > 0]  # log axis
        panel.series.append(
            Series(f"simulado, BFS sobre {variant}", [t for t, _ in pts], [y for _, y in pts])
        )
    ts = sorted(FIG_A3_DIGITISED)
    if max(ts) > runs["M0"]["steps"]:  # smoke runs fewer steps: compare only the points it covers
        ts = [t for t in ts if t <= runs["M0"]["steps"]]
    panel.series.append(
        Series(
            "Fig. A.3",
            [float(t) for t in ts],
            [FIG_A3_DIGITISED[t] for t in ts],
            reference=True,
            source=source,
        )
    )
    table = Report(title="Meseta de Acc(M_t)")
    for variant, run in runs.items():
        plateau = run["plateau"][0] if isinstance(run["plateau"], list) else run["plateau"]
        table.add(f"meseta, BFS sobre {variant} (último paso: {run['steps']:,})", measured(run["mean"][-1]))
        table.add(f"límite de la meseta (cierre transitivo de M₀), BFS sobre {variant}", measured(plateau))
    notes = [
        "La meseta depende del grafo M₀ sorteado (semilla 0); la figura publicada no da su semilla.",
        f"Puntos de referencia: {source}; no son texto de la memoria.",
    ]
    return Rendered(tables=[table], panels=[panel], notes=notes, data={"runs": runs})
