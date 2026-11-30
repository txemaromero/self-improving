"""Extractors for §3.2–3.6 and App. B.1–B.3 (SBP).

They read the stage markers of the SBP pipeline (``stages/<stage>/_SUCCESS``, written as each stage ends,
so a run stopped after ``eval`` is enough for Table 3.2) and the files the stages write
(``stages/pairing/stats.json``). The Table 3.2 arithmetic reuses :func:`csia.sbp.eval.report.compare_runs`.
Perplexity normalisation is unknown (DECISIONS D-SBP-7): deltas, not absolute perplexities, compare.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from csia.core.eval.references import ReferenceValue, Report
from csia.reproduce.extract import Context, dig, extractor, read_json
from csia.reproduce.render import NotAvailable, Panel, Rendered, Series, measured

if TYPE_CHECKING:
    from csia.sbp.config import SBPRunConfig

SCALE_LABEL = {"200b": "escala 200B", "1t_3b": "escala 1T (3B)", "1t_6b": "escala 1T (6B)"}
ARM_LABEL = {"baseline": "línea base", "sbp": "SBP", "oracle": "oráculo"}
TOKENS_PER_STEP = 2048 * 4096  # §3.4.2 (L2363-2364): batch 2,048 × context 4,096 = 8M tokens per step
FIG3_3_STEPS = (2000, 3000, 4000, 5000, 9000, 21000)  # Fig. 3.3 markers (references.yaml, vector geometry)
FIG3_3_BUDGET = 200e9  # 200B-scale (§3.4.2)
STAND_INS = {  # measured where the thesis benchmark is not available (smoke / dev); no reference
    "heldout": "heldout del pool (perplejidad por token)",
    "mmlu_5shot_synthetic": "MMLU sintético 5-shot (perplejidad)",
    "synthetic_mc": "opción múltiple sintética (exactitud, %)",
}
SWEEPS = {  # Figs. B.3-B.5: thesis amounts of synthetic tokens (B) and the training budget (B), App. B.1.2
    "200b": ((0, 25, 50, 75, 100), 200),
    "1t_3b": ((0, 125, 250), 1000),
    "1t_6b": ((0, 125, 250), 1000),
}


# --------------------------------------------------------------------------- helpers
def _n(x: Any) -> str:
    """Integer with Spanish thousands separators (prose): 1620 -> "1.620"."""
    return f"{int(x):,}".replace(",", ".")


def _f(x: float, fmt: str = ".4g") -> str:
    """Number with a decimal comma (prose): 4.19 -> "4,19"."""
    return format(float(x), fmt).replace(".", ",")


@dataclass
class SBPRun:
    cfg: SBPRunConfig
    run_dir: Path

    @property
    def scale_key(self) -> str:
        return self.cfg.eval.report_scale

    def stage(self, name: str) -> dict[str, Any]:
        """Outputs of a finished stage; :class:`NotAvailable` if it has not run or was skipped."""
        data = read_json(self.run_dir / "stages" / name / "_SUCCESS")
        out = data.get("outputs", {}) if isinstance(data, dict) else {}
        if out.get("skipped"):
            reason = out.get("reason", "its arm is not in pretrain.arms")
            raise NotAvailable(f"stage {name} was skipped in {self.run_dir.as_posix()}: {reason}")
        return dict(out)

    def has_stage(self, name: str) -> bool:
        try:
            self.stage(name)
        except NotAvailable:
            return False
        return True


def sbp_runs(ctx: Context) -> list[SBPRun]:
    from csia.core.config import load_config
    from csia.sbp.config import SBPRunConfig

    runs = []
    for i, st in enumerate(ctx.steps):
        if st.produces_run_dir and st.config is not None:
            cfg = load_config(ctx.cwd / st.config, SBPRunConfig, st.overrides)
            runs.append(SBPRun(cfg, ctx.run_dir(i)))
    if not runs:
        raise NotAvailable("no SBP run in the steps of this result")
    return runs


def _ref(ctx: Context, key: str) -> ReferenceValue | None:
    return ctx.refs(key).get(key)


def _flat_metrics(run: SBPRun) -> dict[str, dict[str, float]]:
    from csia.sbp.eval.config import arm_metrics

    results = dig(run.stage("eval"), "results")
    return {arm: arm_metrics(r["metrics"]) for arm, r in results.items()}


def _arm_fractions(run: SBPRun) -> dict[str, float]:
    """Synthetic share of every trained arm (``mixture.synthetic_fraction``; the baseline and oracle are 0)."""
    out: dict[str, float] = {}
    for name in ("baseline", "oracle"):
        if run.has_stage(name):
            out[name] = float(run.stage(name).get("mixture", {}).get("synthetic_fraction", 0.0))
    if run.has_stage("sbp"):
        for arm, info in run.stage("sbp").get("arms", {}).items():
            out[arm] = float(info["mixture"]["synthetic_fraction"])
    return out


def _thesis_metrics() -> tuple[str, ...]:
    from csia.sbp.eval.report import PERPLEXITY_METRICS, QA_METRICS

    return (*PERPLEXITY_METRICS, *QA_METRICS)


def _unit(metric: str) -> str:
    from csia.sbp.eval.report import AVERAGE_QA, QA_METRICS

    return "%" if metric in (*QA_METRICS, AVERAGE_QA, "synthetic_mc") else ""


def _label(metric: str) -> str:
    from csia.sbp.eval.report import LABELS, PERPLEXITY_METRICS

    arrow = "↓" if metric in (*PERPLEXITY_METRICS, "heldout", "mmlu_5shot_synthetic") else "↑"
    return f"{LABELS.get(metric, STAND_INS.get(metric, metric))} {arrow}"


# --------------------------------------------------------------------------- Table 3.2
@extractor("tab3_2")
def tab3_2(ctx: Context) -> Rendered:
    from csia.sbp.eval.report import AVERAGE_QA, PERPLEXITY_METRICS, QA_METRICS, SCALES, compare_runs

    by_scale: dict[str, tuple[SBPRun, dict[str, Any]]] = {}
    notes: list[str] = []
    for run in sbp_runs(ctx):
        flat = _flat_metrics(run)
        if "baseline" not in flat:
            raise NotAvailable(f"{run.run_dir.as_posix()}: the eval stage has no baseline arm")
        table = compare_runs(
            flat["baseline"],
            flat.get("sbp", {}),
            flat.get("oracle", {}),
            perplexity_metrics=(*PERPLEXITY_METRICS, "heldout", "mmlu_5shot_synthetic"),
            qa_metrics=QA_METRICS if run.cfg.eval.qa == "harness" else (),
        )
        stand_in_mc = compare_runs(  # its "average" row is the synthetic MC itself: never a thesis row
            flat["baseline"],
            flat.get("sbp", {}),
            flat.get("oracle", {}),
            perplexity_metrics=(),
            qa_metrics=("synthetic_mc",),
        )
        if run.scale_key in by_scale:
            notes.append(f"Dos ejecuciones con la escala {run.scale_key}: se usa la primera.")
            continue
        rows = {r.metric: r for r in table.rows}
        rows.update({r.metric: r for r in stand_in_mc.rows if r.metric == "synthetic_mc"})
        by_scale[run.scale_key] = (run, rows)

    tables = []
    for scale in SCALES:
        run_rows = by_scale.get(scale)
        rows = run_rows[1] if run_rows else {}
        where = (
            f" (medido: {run_rows[0].cfg.run.name}, {run_rows[0].cfg.run.scale.value})" if run_rows else ""
        )
        rep = Report(f"Tabla 3.2, {SCALE_LABEL[scale]}{where}")
        for m in (*PERPLEXITY_METRICS, *QA_METRICS, AVERAGE_QA):
            r = rows.get(m)
            u = _unit(m)
            du = "pp" if u else ""
            rep.add(
                f"{_label(m)}: línea base",
                measured(None if r is None else r.baseline, u),
                _ref(ctx, f"table3_2/{scale}/{m}/baseline"),
            )
            rep.add(
                f"{_label(m)}: Δ SBP",
                measured(None if r is None else r.delta_sbp, du),
                _ref(ctx, f"table3_2/{scale}/{m}/sbp_delta"),
            )
            rep.add(
                f"{_label(m)}: Δ oráculo",
                measured(None if r is None else r.delta_oracle, du),
                _ref(ctx, f"table3_2/{scale}/{m}/oracle_delta"),
            )
        avg = rows.get(AVERAGE_QA)
        rep.add(
            "Media QA: % del Δ del oráculo que capta SBP",
            measured(None if avg is None else avg.captured_pct, "%"),
            _ref(ctx, f"captured/{scale}"),
        )
        tables.append(rep)

    data: dict[str, Any] = {}
    for scale, (run, rows) in by_scale.items():
        sub = Report(f"Sustitutos medidos en {run.cfg.run.name} ({run.cfg.run.scale.value}); sin referencia")
        for m in STAND_INS:
            r = rows.get(m)
            if r is None:
                continue
            u = _unit(m)
            du = "pp" if u else ""
            sub.add(f"{_label(m)}: línea base", measured(r.baseline, u))
            sub.add(f"{_label(m)}: Δ SBP", measured(r.delta_sbp, du))
            sub.add(f"{_label(m)}: Δ oráculo", measured(r.delta_oracle, du))
            sub.add(f"{_label(m)}: % del Δ del oráculo que capta SBP", measured(r.captured_pct, "%"))
        if sub.rows:
            tables.append(sub)
        data[scale] = {
            "run_dir": run.run_dir.as_posix(),
            "rows": {k: asdict(v) for k, v in rows.items()},
        }
    notes += [
        "La normalización de las perplejidades de la memoria es desconocida (DECISIONS D-SBP-7): compara los Δ "
        "y el % captado, no los valores absolutos.",
        "El % captado de la memoria es el del texto (2,32/5,54 = 42 %, L2412; 0,84/1,73 = 48 %, L2452; "
        "1,32/2,26 = 58 %, L2454); el pie de la tabla dice «roughly 43 %» (D-SBP-11).",
    ]
    missing = [SCALE_LABEL[s] for s in SCALES if s not in by_scale]
    if missing:
        notes.append(
            f"Sin ejecución en este plan para: {', '.join(missing)}; se muestran solo los valores de la memoria."
        )
    if ctx.scale != "paper":
        notes.append(
            "Fuera de `paper` no hay OpenWebText2, LAMBADA ni MMLU locales y la QA es sintética (smoke) o "
            "lm-eval sobre un modelo pequeño (dev); la memoria advierte que SBP «cannot be scaled down» (§3.7.1)."
        )
    return Rendered(tables=tables, notes=notes, data=data)


# --------------------------------------------------------------------------- Fig. 3.3
@extractor("fig3_3")
def fig3_3(ctx: Context) -> Rendered:
    run = sbp_runs(ctx)[0]
    results = dig(run.stage("eval"), "results")
    owt2 = any("curve_openwebtext2" in r for r in results.values())
    key, dataset = ("curve_openwebtext2", "OpenWebText2") if owt2 else ("curve", "heldout del pool")
    budget = run.cfg.pretrain.budget_tokens
    xlabel = "Cómputo (% del presupuesto de tokens)"
    panel = Panel("(a) Pérdida de test", xlabel, "Pérdida de test (nats/token)", logx=True)
    measured_curves: dict[str, dict[float, float]] = {}
    for arm in ("baseline", "sbp", "oracle"):
        pts = sorted(results.get(arm, {}).get(key, []), key=lambda p: p["tokens_seen"])
        if pts:
            curve = {100.0 * p["tokens_seen"] / budget: float(p["loss"]) for p in pts}
            measured_curves[arm] = curve
            panel.series.append(Series(f"{ARM_LABEL[arm]} ({dataset})", list(curve), list(curve.values())))
    if not panel.series:
        raise NotAvailable(
            "the eval stage has no loss curves (eval.curves is off or the arms have no snapshots)"
        )
    source = (
        "Fig. 3.3 (L2450), centros de los marcadores en la geometría vectorial del PDF (±0,001; aproximada)"
    )
    ref_curves: dict[str, dict[float, float]] = {}
    for arm in ("baseline", "sbp", "oracle"):
        refs = [(k, _ref(ctx, f"fig3_3/{arm}/loss_at_step_{k}")) for k in FIG3_3_STEPS]
        curve = {100.0 * k * TOKENS_PER_STEP / FIG3_3_BUDGET: r.value for k, r in refs if r is not None}
        if curve:
            ref_curves[arm] = curve
            panel.series.append(
                Series(
                    f"{ARM_LABEL[arm]} (OpenWebText2)",
                    list(curve),
                    list(curve.values()),
                    reference=True,
                    source=source,
                )
            )
    panels = [panel]
    # the thesis curves share one style, so the comparisons with the baseline get their own panels
    for arm, letter in (("sbp", "b"), ("oracle", "c")):
        diff = Panel(f"({letter}) {ARM_LABEL[arm]} − línea base", xlabel, "Δ pérdida (nats/token)", logx=True)
        for curves, reference in ((measured_curves, False), (ref_curves, True)):
            if arm in curves and "baseline" in curves:
                xs = [x for x in curves[arm] if x in curves["baseline"]]
                ys = [curves[arm][x] - curves["baseline"][x] for x in xs]
                label = f"{ARM_LABEL[arm]} − línea base" + ("" if reference else f" ({dataset})")
                src = "Fig. 3.3 (L2450): diferencia de dos marcadores leídos de la geometría vectorial (aproximada)"
                diff.series.append(
                    Series(label, xs, ys, reference=reference, source=src if reference else "")
                )
        if diff.series:
            panels.append(diff)
    finals = {arm: c[max(c)] for arm, c in measured_curves.items()}
    notes = [
        f"Medido: {dataset}, una instantánea cada {run.cfg.pretrain.train.snapshot_every} pasos y el modelo "
        f"final; presupuesto de {_n(budget)} tokens por brazo. Memoria: OpenWebText2, 200B tokens; sus "
        "marcadores caen en los pasos 2.000, 3.000, 4.000, 5.000, 9.000 y 21.000 de 8.388.608 tokens "
        "(8,4–88 % del presupuesto).",
        "En la memoria SBP empieza por encima de la línea base y acaba por debajo mientras la línea base se "
        "estanca (§3.5.1, L2415-2424): sus curvas ajustadas se cruzan hacia 67B tokens (34 % del presupuesto); "
        "en los marcadores, SBP sigue por encima a 75,5B y queda por debajo a 176,2B.",
        "Los paneles (b) y (c) restan la línea base, que es la comparación que la normalización desconocida de "
        "la memoria permite (D-SBP-7); por debajo de 0, el brazo tiene menos pérdida que la línea base.",
    ]
    if "sbp" in finals and "baseline" in finals:
        below = finals["sbp"] < finals["baseline"]
        notes.append(
            f"Medido al final: SBP {_f(finals['sbp'], '.4f')} frente a línea base {_f(finals['baseline'], '.4f')} "
            f"({'por debajo' if below else 'por encima'})"
            + (f"; oráculo {_f(finals['oracle'], '.4f')}." if "oracle" in finals else ".")
        )
    return Rendered(panels=panels, notes=notes, data={"run_dir": run.run_dir.as_posix(), "curves": key})


# --------------------------------------------------------------------------- Table 3.3
def _quality_measured(row: dict[str, Any] | None, metric: str) -> Any:
    if row is None:
        return None
    if metric == "duplicate_1m":
        d = row.get("duplicate_1m")
        return None if d is None else measured(100 * float(d["duplicate_fraction"]), "%", n=int(d["n_docs"]))
    r = row.get(metric)
    if r is None or r.get("rate") is None:
        return None
    ci = r.get("ci")
    return measured(
        100 * float(r["rate"]),
        "%",
        ci=None if ci is None or None in ci else (100 * float(ci[0]), 100 * float(ci[1])),
        n=int(r["n"]),
    )


@extractor("tab3_3")
def tab3_3(ctx: Context) -> Rendered:
    from csia.sbp.analysis.quality_metrics import LABELS, QUALITY_METRICS

    rows_by_scale: dict[str, dict[str, Any]] = {}
    real: dict[str, Any] | None = None
    real_from = ""
    for run in sbp_runs(ctx):
        rows = dig(run.stage("analysis"), "quality", "rows")
        rows_by_scale.setdefault(run.scale_key, rows.get("synthetic"))
        if real is None and rows.get("real") is not None:
            real, real_from = rows["real"], run.cfg.run.name
    rep = Report("Tabla 3.3: calidad de los documentos sintetizados (todas las métricas, menor es mejor)")
    for scale in ("200b", "1t_3b", "1t_6b"):
        row = rows_by_scale.get(scale)
        for m in QUALITY_METRICS:
            rep.add(
                f"{SCALE_LABEL[scale]} / {LABELS[m]} ↓",
                _quality_measured(row, m),
                _ref(ctx, f"table3_3/{scale}/{m}"),
            )
    for m in ("repetition", "duplicate_1m", "non_factual"):  # pair metrics are n.a. for real data
        rep.add(f"datos reales / {LABELS[m]} ↓", _quality_measured(real, m), _ref(ctx, f"table3_3/real/{m}"))
    notes = [
        "Repetition, Pair-irrelevance y Pair-copying usan prompts de juez diseñados (la memoria no los publica, "
        "D-SBP-3); Non-factual usa el prompt literal de B.2.2. Intervalos: bootstrap al 95 % sobre los ítems.",
        "Duplicate@1M = fracción de documentos con un casi-duplicado de Jaccard ≥ 0,6 por MinHash (D-SBP-6); "
        "la memoria lo define como «fraction of unique documents» pero lo trata como menor-es-mejor.",
        f"Datos reales: muestra de D_pretrain de {real_from or 'ninguna ejecución'}; Pair-irrelevance y "
        "Pair-copying son «n.a.» para datos reales en la memoria.",
    ]
    if ctx.scale == "smoke":
        notes.append(
            "Smoke: jueces MockLLM (reglas sobre solapamiento de palabras); los valores no miden calidad."
        )
    return Rendered(tables=[rep], notes=notes, data={"synthetic": rows_by_scale, "real": real})


# --------------------------------------------------------------------------- Fig. B.2
def _bin_series(label: str, rows: Sequence[dict[str, Any]], rate_key: str = "rate") -> Series | None:
    pts = [
        ((float(r["bin_lo"]) + float(r["bin_hi"])) / 2, float(r[rate_key]))
        for r in rows
        if r.get(rate_key) is not None
    ]
    return Series(label, [x for x, _ in pts], [y for _, y in pts]) if pts else None


def _ref_curve(ctx: Context, prefix: str, label: str, source: str, offset: float = 0.0) -> Series | None:
    refs = sorted(ctx.refs(prefix).items(), key=lambda kv: float(kv[0].rsplit("/", 1)[1]))
    if not refs:
        return None
    xs = [float(k.rsplit("/", 1)[1]) + offset for k, _ in refs]
    return Series(label, xs, [r.value for _, r in refs], reference=True, source=source)


@extractor("figB_2")
def fig_b2(ctx: Context) -> Rendered:
    run = sbp_runs(ctx)[0]
    run.stage("pairing")
    stats = read_json(run.run_dir / "stages" / "pairing" / "stats.json")
    source = "Fig. B.2 (L4964), geometría vectorial del PDF (aproximada)"
    hist = dig(stats, "candidate_similarity_histogram")
    edges, counts = hist["edges"], hist["counts"]
    total = max(1, int(hist.get("total", sum(counts))))
    shares: dict[int, float] = {}
    for lo, hi, c in zip(edges[:-1], edges[1:], counts, strict=True):
        b = int(((lo + hi) / 2) // 0.05)
        shares[b] = shares.get(b, 0.0) + c / total
    keys = sorted(shares)
    pa = Panel(
        "(a) Histograma de similitud de los candidatos top-k",
        "Similitud (intervalos de 0,05)",
        "Fracción de pares",
    )
    pa.series.append(Series("candidatos top-k", [0.05 * b + 0.025 for b in keys], [shares[b] for b in keys]))
    ref_a = _ref_curve(ctx, "figB_2/hist_share/", "100K pares submuestreados", source, offset=0.025)
    if ref_a:
        pa.series.append(ref_a)

    pb = Panel("(b) Pair-copying por intervalo de similitud", "Similitud", "Pair-copying (fracción)")
    pc = Panel("(c) Pair-irrelevance por intervalo de similitud", "Similitud", "Pair-irrelevance (fracción)")
    notes = [
        f"Emparejado (Ap. B.1.1): {_n(stats['n_candidates'])} candidatos top-{stats['ann']['top_k']} → "
        f"{_n(stats['n_above_alpha'])} con similitud > α = {_f(stats['alpha'])} → "
        f"{_n(stats['n_removed_near_duplicates'])} casi-duplicados eliminados → {_n(stats['n_pairs'])} pares en D_ST "
        f"(embedder {stats['embedder']}).",
        "(a) La memoria dibuja un histograma de 100K pares submuestreados (las barras suman ≈118K); aquí se "
        "usan los recuentos exactos de todos los candidatos (D-SBP-17), ambos como fracción por intervalo de 0,05.",
        "(b, c) La memoria rotula los ejes con «(%)», pero los valores son fracciones; el pie de (c) dice "
        "«relevance rate» y el eje Pair-irrelevance, que es lo que se dibuja (verification/sbp.md).",
    ]
    data: dict[str, Any] = {"run_dir": run.run_dir.as_posix(), "histogram": hist}
    rule = _bin_series(
        "eliminados por shingles de 13 tokens (solo pares > α)", stats.get("near_duplicate_rate_by_bin", [])
    )
    if rule:
        pb.series.append(rule)
    if run.has_stage("pair_bins"):
        judged = run.stage("pair_bins")
        for panel, key, label in (
            (pb, "pair_copying_by_bin", "juez Pair-copying"),
            (pc, "pair_irrelevance_by_bin", "juez Pair-irrelevance"),
        ):
            s = _bin_series(label, judged.get(key, []))
            if s:
                panel.series.insert(0, s)
        per_bin = {r["bin_lo"]: r["n"] for r in judged.get("pair_copying_by_bin", [])}
        notes.append(
            f"Juez: {judged.get('judge')}; {_n(judged.get('n_samples', 0))} pares muestreados, hasta "
            f"{_n(run.cfg.pairing.analysis.samples_per_bin)} por intervalo (la memoria usa 1K); n por intervalo: "
            + ", ".join(f"{_f(lo, '.2f')}: {n}" for lo, n in sorted(per_bin.items()))
            + "."
        )
        data["pair_bins"] = judged
    else:
        notes.append(
            "Sin la etapa `pair_bins` (ejecuta `csia sbp pair-analysis`): (b) muestra solo la tasa de la regla de "
            "shingles y (c) queda vacía."
        )
    for panel, prefix, label in (
        (pb, "figB_2/pair_copying/", "Pair-copying"),
        (pc, "figB_2/pair_irrelevance/", "Pair-irrelevance"),
    ):
        ref = _ref_curve(ctx, prefix, label, source)
        if ref:
            panel.series.append(ref)
    if ctx.scale == "smoke":
        notes.append(
            "Smoke: HashEmbedder y jueces MockLLM (reglas sobre solapamiento de palabras); valida la cadena."
        )
    return Rendered(panels=[pa, pb, pc], notes=notes, data=data)


# --------------------------------------------------------------------------- Figs. B.3-B.5
def _sweep(ctx: Context, scale: str) -> Rendered:
    from csia.sbp.eval.report import QA_METRICS, average_qa

    amounts, budget_b = SWEEPS[scale]
    max_share = 100.0 * max(amounts) / budget_b
    runs = sbp_runs(ctx)
    # the sweep comes from the run with most SBP arms; the oracle from that run or the first that has one
    sweep_run = max(runs, key=lambda r: len(r.stage("sbp").get("arms", {})) if r.has_stage("sbp") else 0)
    flat = _flat_metrics(sweep_run)
    shares = _arm_fractions(sweep_run)
    arms = sorted(
        (a for a in flat if a != "oracle" and a in shares and 100 * shares[a] <= max_share + 1e-6),
        key=lambda a: shares[a],
    )
    if len(arms) < 2:
        raise NotAvailable(f"{sweep_run.run_dir.as_posix()}: fewer than two arms of the sweep were evaluated")
    oracle: dict[str, float] = {}
    oracle_from = ""
    for run in [sweep_run, *[r for r in runs if r is not sweep_run]]:
        f = _flat_metrics(run) if run is not sweep_run else flat
        if "oracle" in f:
            oracle, oracle_from = f["oracle"], run.cfg.run.name
            break
    xs = [100.0 * shares[a] for a in arms]
    ref_x = [100.0 * a / budget_b for a in amounts]
    measured_metrics = [m for m in (*_thesis_metrics(), *STAND_INS) if any(m in flat[a] for a in arms)]

    panels = []
    for m in measured_metrics:
        u = _unit(m)
        ylabel = "Exactitud (%)" if u else "Perplejidad"
        p = Panel(_label(m), "Tokens sintéticos (% del presupuesto)", ylabel)
        pts = [(x, flat[a][m]) for x, a in zip(xs, arms, strict=True) if m in flat[a]]
        p.series.append(Series("SBP", [x for x, _ in pts], [y for _, y in pts]))
        if m in oracle:
            p.series.append(Series("oráculo", [0.0, max(xs)], [oracle[m], oracle[m]]))
        if m in _thesis_metrics():
            refs = [(x, _ref(ctx, f"sweep/{scale}/{a}b/{m}")) for x, a in zip(ref_x, amounts, strict=True)]
            pts_r = [(x, r.value) for x, r in refs if r]
            if pts_r:
                p.series.append(
                    Series(
                        "SBP",
                        [x for x, _ in pts_r],
                        [y for _, y in pts_r],
                        reference=True,
                        source=f"{ctx.spec.label} ({ctx.spec.source}); puntos de la Tabla 3.2 exactos, el resto aproximados",
                    )
                )
            o = _oracle_ref(ctx, scale, m)
            if o is not None:
                p.series.append(
                    Series(
                        "oráculo",
                        [0.0, max(ref_x)],
                        [o, o],
                        reference=True,
                        source="Tabla 3.2: línea base + Δ oráculo",
                    )
                )
        panels.append(p)

    rep = Report(f"{ctx.spec.label}: valores por cantidad de tokens sintéticos ({SCALE_LABEL[scale]})")
    by_share = {round(100.0 * shares[a], 1): a for a in arms}
    for m in _thesis_metrics():
        u = _unit(m)
        for a_b, x in zip(amounts, ref_x, strict=True):
            arm = by_share.get(round(x, 1))
            value = flat.get(arm, {}).get(m) if arm else None
            rep.add(
                f"{_label(m)}, {a_b}B ({_f(x, 'g')} %)",
                measured(value, u),
                _ref(ctx, f"sweep/{scale}/{a_b}b/{m}"),
            )
        o = _oracle_ref(ctx, scale, m)
        rep.add(
            f"{_label(m)}, oráculo",
            measured(oracle.get(m), u),
            None
            if o is None
            else ReferenceValue(f"table3_2/{scale}/{m}", o, "Tabla 3.2 (L2386): línea base + Δ oráculo", u),
        )
    if scale in ("1t_3b", "1t_6b"):
        avgs = {a: average_qa(flat[a], QA_METRICS) for a in arms}
        best = max((a for a in arms if avgs[a] is not None), key=lambda a: avgs[a] or 0.0, default=None)
        rep.add(
            "Fracción sintética con la mejor exactitud QA media",
            measured(None if best is None else 100.0 * shares[best], "%"),
            _ref(ctx, f"sweep/optimal_synthetic_share/{scale[-2:]}"),
        )
    arm_list = ", ".join(f"{a} ({_f(100 * shares[a], 'g')} %)" for a in arms)
    notes = [
        f"Medido: brazos {arm_list} de {sweep_run.cfg.run.name}; "
        f"oráculo de {oracle_from or 'ninguna ejecución'}. El eje x va en % del presupuesto (memoria: "
        f"{', '.join(str(a) for a in amounts)}B de {budget_b}B) para comparar escalas.",
        "Referencias: 0B y la cantidad de la Tabla 3.2 son exactas (línea base y línea base + Δ SBP); el resto "
        "se leyó de la figura y es aproximado (comprobado contra la geometría vectorial del PDF: ±0,05). El "
        "oráculo es línea base + Δ oráculo de la Tabla 3.2, que coincide con la línea de la figura (±0,006).",
        "Perplejidades con normalización desconocida (D-SBP-7): compara tendencias, no valores absolutos.",
    ]
    if ctx.scale == "smoke":
        notes.append(
            "Smoke: modelo diminuto y métricas sustitutas (heldout, MMLU sintético, opción múltiple sintética); "
            "los paneles de los benchmarks de la memoria no tienen medida y sus valores están en la tabla."
        )
        if scale != "200b":
            notes.append(
                "No hay escala 1T en smoke: se reutilizan las ejecuciones de la Fig. B.3 con las mismas fracciones "
                f"(hasta el {_f(max_share, 'g')} %), sin distinción de tamaño de modelo."
            )
    if not panels:
        raise NotAvailable("no evaluated metric is shared by the arms of the sweep")
    return Rendered(
        tables=[rep],
        panels=panels,
        notes=notes,
        data={"arms": {a: flat[a] for a in arms}, "shares": shares, "oracle": oracle},
    )


def _oracle_ref(ctx: Context, scale: str, metric: str) -> float | None:
    base = _ref(ctx, f"table3_2/{scale}/{metric}/baseline")
    delta = _ref(ctx, f"table3_2/{scale}/{metric}/oracle_delta")
    return None if base is None or delta is None else round(base.value + delta.value, 4)


@extractor("figB_3")
def fig_b3(ctx: Context) -> Rendered:
    return _sweep(ctx, "200b")


@extractor("figB_4")
def fig_b4(ctx: Context) -> Rendered:
    return _sweep(ctx, "1t_3b")


@extractor("figB_5")
def fig_b5(ctx: Context) -> Rendered:
    return _sweep(ctx, "1t_6b")


# --------------------------------------------------------------------------- Table B.1
@extractor("tabB_1")
def tab_b1(ctx: Context) -> Rendered:
    from csia.sbp.analysis.random_pairs import TABLE_B1

    run = sbp_runs(ctx)[0]
    if not run.has_stage("random_pairs"):
        raise NotAvailable(
            f"{run.run_dir.as_posix()}: no random_pairs stage; run `csia sbp pair-analysis -c <config>`"
        )
    out = run.stage("random_pairs")
    sim = dig(out, "similarity")
    rep = Report("Tabla B.1: similitud coseno media entre d1 y el documento objetivo")
    for name, label in TABLE_B1.items():
        s = sim.get(name)
        rep.add(
            f"{label}: media",
            None if s is None else measured(s["mean"], n=int(s["n"])),
            _ref(ctx, f"table_b1/{name}/mean"),
        )
    for name, label in TABLE_B1.items():
        s = sim.get(name)
        if s is not None:
            rep.add(f"{label}: desviación típica (la memoria no la da)", measured(s["std"], n=int(s["n"])))
    rnd = out.get("random_synth", {})
    notes = [
        f"Embedder: {out.get('embedder')} (memoria: Qwen3-Embedding-0.6B); las similitudes solo son comparables "
        "con el mismo embedder.",
        f"Sintetizador de pares aleatorios: {_n(rnd.get('pairs', 0))} pares (los d1 de D_ST con un d2 al azar), "
        f"{_n(rnd.get('steps', 0))} pasos desde la línea base con la receta del sintetizador de SBP; la memoria no "
        "dice cómo sorteó los pares (App. B.1.3).",
    ]
    if ctx.scale == "smoke":
        notes.append(
            f"Smoke: HashEmbedder (bolsa de palabras con hash) y sintetizadores diminutos ({_n(rnd.get('steps', 0))} pasos "
            "de synthesizer-tuning); valida la cadena, no el efecto de la memoria."
        )
    return Rendered(tables=[rep], notes=notes, data={"run_dir": run.run_dir.as_posix(), **out})
