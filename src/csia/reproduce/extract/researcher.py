"""Extractors for Chapter 4 and App. C (automated researcher, ``csia.researcher``).

The environment and the models of each run are read from its ``config.resolved.yaml``. The packaged ``toy``
environment has no counterpart in the thesis: its numbers are drawn in panels and rows of their own, titled
as such, and the thesis' GRPO and nanoGPT values go into separate "memoria" panels (they share a panel only
with measured runs of the same environment). Thesis values come from ``csia/researcher/references.yaml``;
most were read from the figures' vector geometry and are marked approximate there.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from csia.core.config.loader import yaml_load
from csia.core.data import read_jsonl
from csia.core.eval.references import ReferenceValue, Report
from csia.reproduce.extract import Context, dig, extractor, read_json
from csia.reproduce.render import NotAvailable, Panel, Rendered, Series, measured

THESIS_ENVS = ("nanogpt", "grpo")  # Fig. 4.6 order: nanoGPT on the left, GRPO on the right (L3242)
ENV_LABEL = {"grpo": "GRPO", "nanogpt": "nanoGPT"}
# references.yaml model key → label; the models of the thesis (DECISIONS D-RES-15)
MODELS = {
    "claude_4_5_opus": "Claude-4.5-Opus",
    "claude_4_5_sonnet": "Claude-4.5-Sonnet",
    "gpt_5": "GPT-5",
    "gemini_3": "Gemini 3",
    "kimi_k2_thinking": "Kimi-K2-Thinking",
    "qwen3_235b_a22b": "Qwen3-235B-A22B",
}
SEARCH_MODELS = ("claude_4_5_opus", "claude_4_5_sonnet", "gpt_5")  # §4.5.2 (L3313–3314)
TAB42_MODELS = ("gpt_5", "claude_4_5_sonnet", "claude_4_5_opus")  # row order of Table 4.2 (L3322)
# (substring of the API model id, references.yaml key, the id that results/researcher.yaml uses for it)
MODEL_IDS = (
    ("opus", "claude_4_5_opus", "claude-opus-4-5"),
    ("sonnet", "claude_4_5_sonnet", "claude-sonnet-4-5"),
    ("gpt-5", "gpt_5", "gpt-5"),
    ("gemini", "gemini_3", "gemini-3-pro-preview"),
    ("kimi", "kimi_k2_thinking", "kimi-k2-thinking"),
    ("qwen3-235b", "qwen3_235b_a22b", "qwen/qwen3-235b-a22b"),
)
SHORT = {
    "claude_4_5_opus": "Opus",
    "claude_4_5_sonnet": "Sonnet",
    "gpt_5": "GPT-5",
    "gemini_3": "Gemini 3",
    "kimi_k2_thinking": "Kimi K2",
    "qwen3_235b_a22b": "Qwen3",
}
ROWS = {"self": "Autoejecución", "executor_gpt5": "Ejecución con GPT-5"}  # Fig. 4.3 rows (L3062)
CATEGORIES = {"hyperparameter": "hiperparámetro", "algorithmic": "algorítmica"}  # Table 4.2 (L3322)


# --------------------------------------------------------------------------- runs
@dataclass
class Run:
    """A researcher run directory and what its resolved config says about it."""

    path: Path
    cfg: dict[str, Any]

    @property
    def env(self) -> str:
        return str(self.cfg.get("env", "toy"))

    @property
    def ideator(self) -> str:
        return str(dig(self.cfg, "ideator", "llm", "model"))

    @property
    def executor(self) -> str:
        exe = self.cfg.get("executor_llm")  # None: self-execution (researcher/config.py)
        return self.ideator if not exe else str(exe.get("model", self.ideator))

    @property
    def thesis_env(self) -> bool:
        return self.env in THESIS_ENVS

    @property
    def model_key(self) -> str | None:
        return _model_key(self.ideator)

    @property
    def row(self) -> str:
        if self.executor == self.ideator:
            return "self"
        return "executor_gpt5" if _model_key(self.executor) == "gpt_5" else f"executor {self.executor}"

    @property
    def label(self) -> str:
        key = self.model_key
        if key is None:
            return "MockLLM" if self.ideator.startswith("mock") else self.ideator
        thesis_id = next(i for _, k, i in MODEL_IDS if k == key)
        if self.ideator.lower() == thesis_id:
            return MODELS[key]
        return f"{self.ideator} (en lugar de {MODELS[key]})"

    @property
    def row_label(self) -> str:
        return ROWS.get(self.row, self.row)

    def records(self, sub: str) -> list[list[dict[str, Any]]]:
        return _epochs(self.path / sub)


def _short(run: Run) -> str:
    """Short x-axis name: the thesis model's short name, or the run's label when it is another model."""
    key = run.model_key
    return SHORT[key] if key is not None and run.label == MODELS[key] else run.label


def _model_key(model_id: str) -> str | None:
    low = model_id.lower()
    return next((key for pattern, key, _ in MODEL_IDS if pattern in low), None)


def _run(path: Path) -> Run:
    cfg_path = path / "config.resolved.yaml"
    if not cfg_path.exists():
        raise NotAvailable(f"{cfg_path.as_posix()} not found")
    cfg = yaml_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise NotAvailable(f"{cfg_path.as_posix()} is not a mapping")
    return Run(path, cfg)


def _thesis_order(run: Run) -> tuple[int, int, int]:
    """Runs without a thesis counterpart first, then GRPO before nanoGPT, models as in Table 4.2."""
    env = ("grpo", "nanogpt").index(run.env) if run.thesis_env else -1
    key = run.model_key
    return (int(run.thesis_env), env, TAB42_MODELS.index(key) if key in TAB42_MODELS else len(TAB42_MODELS))


def _runs(ctx: Context, command: str) -> list[Run]:
    seen: dict[Path, Run] = {}
    for path in ctx.run_dirs(command):
        seen.setdefault(path.resolve(), _run(path))
    if not seen:
        raise NotAvailable(f"no `researcher {command}` step in this plan")
    return list(seen.values())


def _epochs(directory: Path, stem: str = "epoch") -> list[list[dict[str, Any]]]:
    """``<stem>_000.jsonl``, ``<stem>_001.jsonl``, … up to the first missing epoch (search/store.py)."""
    out: list[list[dict[str, Any]]] = []
    while (path := directory / f"{stem}_{len(out):03d}.jsonl").exists():
        out.append(list(read_jsonl(path)))
    if not out:
        raise NotAvailable(f"{directory.as_posix()}/{stem}_000.jsonl not found: run the step first")
    return out


# --------------------------------------------------------------------------- metrics and labels
def _metric(env: str) -> Any:
    from csia.researcher.env.base import load_env

    try:
        return load_env(env).spec.metric
    except FileNotFoundError as exc:
        raise NotAvailable(f"environment {env!r} not found: {exc}") from exc


def _env_label(env: str) -> str:
    return ENV_LABEL.get(env, f"{env} (sin equivalente en la memoria)")


def _metric_label(env: str) -> str:
    return {"grpo": "exactitud (MATH)", "nanogpt": "pérdida de validación"}.get(env, f"exactitud ({env})")


def _value_label(env: str) -> str:
    return {"grpo": "exactitud (MATH)", "nanogpt": "recompensa (1/pérdida)"}.get(env, f"exactitud ({env})")


def _values(records: Iterable[dict[str, Any]], key: str = "value") -> list[float]:
    """Finite ``key`` of the executed ideas (value not None; metrics.py, D-RES-12)."""
    out = []
    for r in records:
        v = r.get(key)
        if r.get("value") is not None and v is not None and math.isfinite(float(v)):
            out.append(float(v))
    return out


def _best(values: Sequence[float], direction: str = "max") -> float | None:
    if not values:
        return None
    return max(values) if direction == "max" else min(values)


def _all_refs(ctx: Context) -> dict[str, ReferenceValue]:
    return ctx.refs("")


def _src(*refs: ReferenceValue) -> str:
    """Citation of a reference series, saying which points were read from the figure."""
    sources = list(dict.fromkeys(r.source for r in refs))
    approx = sum("approximate" in r.note for r in refs)
    tail = (
        ""
        if not approx
        else (" (aproximado)" if approx == len(refs) else f" ({approx} de {len(refs)} aproximados)")
    )
    return "; ".join(sources) + tail


def _num(v: float | None) -> str:
    """A number for Spanish prose (decimal comma)."""
    return "—" if v is None else f"{v:.4g}".replace(".", ",")


def _pct(v: float | None) -> float | None:
    return None if v is None else 100.0 * v


# --------------------------------------------------------------------------- Fig. 4.3
def _bon_stats(records: Sequence[dict[str, Any]], env: str) -> dict[str, Any]:
    direction = _metric(env).direction
    metrics = _values(records, "metric")
    return {
        "n": len(records),
        "completed": len(_values(records)),
        "completion": len(_values(records)) / len(records) if records else None,
        "average": mean(metrics) if metrics else None,
        "best": _best(metrics, direction),
    }


@extractor("fig4_3")
def fig4_3(ctx: Context) -> Rendered:
    refs = _all_refs(ctx)
    measured_runs: list[tuple[Run, dict[str, Any]]] = []
    for run in _runs(ctx, "best-of-n"):
        pool = run.records("best_of_n")[0]
        n = int(dig(run.cfg, "best_of_n", "n"))
        measured_runs.append((run, _bon_stats(pool[:n], run.env)))

    groups: dict[tuple[str, str], list[tuple[Run, dict[str, Any]]]] = {}
    for run, st in measured_runs:
        groups.setdefault((run.row, run.env), []).append((run, st))
    thesis_panels = [(row, env) for row in ROWS for env in ("grpo", "nanogpt")]  # Fig. 4.3: (a)–(d)
    panels: list[Panel] = []
    notes: list[str] = []
    for row, env in [*(g for g in groups if g not in thesis_panels), *thesis_panels]:
        group = groups.get((row, env), [])
        drawn = [(r, st) for r, st in group if st["average"] is not None]
        keys = [r.model_key for r, _ in drawn]
        names = [_short(r) for r, _ in drawn]
        if not drawn:  # a thesis panel without runs: the thesis' models
            found = [k for k in MODELS if f"fig4_3/{row}/{env}/{k}/average" in refs]
            keys, names = [k for k in found], [SHORT[k] for k in found]
        x = [float(i) for i in range(len(keys))]
        series = [
            Series(f"{what} (medido)", x, [st[stat] for _, st in drawn])
            for what, stat in (("media", "average"), ("mejor", "best"))
            if drawn
        ]
        pairs = [[refs.get(f"fig4_3/{row}/{env}/{k}/{stat}") for k in keys] for stat in ("average", "best")]
        if (row, env) in thesis_panels and keys and all(r is not None for pair in pairs for r in pair):
            for what, pair in zip(("media", "mejor"), pairs, strict=True):
                vals = [r for r in pair if r is not None]
                series.append(Series(what, x, [r.value for r in vals], reference=True, source=_src(*vals)))
        elif (row, env) in thesis_panels and drawn:
            notes.append(
                f"{ROWS[row]} ({ENV_LABEL[env]}): no todos los ideadores medidos tienen valor en la memoria; las "
                "referencias de ese panel están solo en la tabla."
            )
        if (row, env) in thesis_panels:
            title = f"({'abcd'[thesis_panels.index((row, env))]}) {ROWS[row]} ({ENV_LABEL[env]})"
            title += "" if group else ": solo memoria"
        else:
            title = f"{_env_label(env)}: {ROWS.get(row, row).lower()}, best-of-N"
        panels.append(Panel(title, "ideador", _metric_label(env), series, kind="bar", categories=list(names)))

    table = Report("Best-of-N por ideador (Fig. 4.3)")
    measured_keys: set[str] = set()
    stats = (("completion", "tasa de finalización"), ("average", "rendimiento medio"), ("best", "mejor"))
    for run, st in measured_runs:
        prefix = f"{_env_label(run.env)} · {run.row_label} · {run.label}"
        for stat, what in stats:
            key = f"fig4_3/{run.row}/{run.env}/{run.model_key}/{stat}"
            measured_keys.add(key)
            value = measured(_pct(st[stat]), "%") if stat == "completion" else measured(st[stat])
            extra = f" (N = {st['n']}, {st['completed']} ejecutadas)" if stat == "completion" else ""
            table.add(f"{prefix}: {what}{extra}", value, refs.get(key) if run.thesis_env else None)
    for row, env in thesis_panels:
        for model, name in MODELS.items():
            for stat, what in stats:
                key = f"fig4_3/{row}/{env}/{model}/{stat}"
                if key in refs and key not in measured_keys:
                    extra = " (N = 50)" if stat == "completion" else ""
                    table.add(f"{ENV_LABEL[env]} · {ROWS[row]} · {name}: {what}{extra}", None, refs[key])
    notes += [
        "La memoria muestrea y ejecuta N = 50 ideas por modelo (§4.3.1, L3071); la media y el mejor se toman "
        "sobre las ideas ejecutadas con éxito y la tasa de finalización cuenta las ideas con resultado válido "
        "(L3072–3076, D-RES-12). En nanoGPT se representa la pérdida (menor es mejor), como en la figura.",
        "Valores de la memoria: leídos de la geometría vectorial de la Fig. 4.3 (aproximados). El texto da "
        "además 60,4 % (Sonnet, GRPO) y 3,237 (Opus, nanoGPT) (L3078–3080), las tasas de Sonnet 84 % frente a "
        "42 % con GPT-5 en GRPO y 90 % frente a 78 % en nanoGPT (L3084–3087), y 50,2 % y 3,238 de Qwen3-235B "
        "(L3090–3091), que coinciden con los leídos. Líneas base del pie: 0,480 y 3,255 (L3063–3064).",
    ]
    if any(not r.thesis_env for r, _ in measured_runs):
        notes.append(
            "El entorno `toy` no tiene equivalente en la memoria: sus barras no se comparan con las de GRPO o "
            "nanoGPT, que aparecen en paneles propios marcados «solo memoria»."
        )
    for run, _ in measured_runs:
        n_used = int(dig(run.cfg, "best_of_n", "n"))
        if max([n_used, *dig(run.cfg, "best_of_n", "budgets")]) > n_used:
            notes.append(
                f"{run.label} ({_env_label(run.env)}): best-of-{n_used} son las primeras {n_used} ideas del pool "
                "de la Fig. 4.7 (DECISIONS D-RES-18)."
            )
    data = {
        "runs": [
            {"path": r.path.as_posix(), "env": r.env, "ideator": r.ideator, "executor": r.executor, **st}
            for r, st in measured_runs
        ]
    }
    return Rendered(tables=[table], panels=panels, notes=notes, data=data)


# --------------------------------------------------------------------------- Fig. 4.6
def _search(run: Run) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from csia.researcher.search.metrics import per_epoch

    records = [r for epoch in run.records("search") for r in epoch]
    return records, per_epoch(records)


@extractor("fig4_6")
def fig4_6(ctx: Context) -> Rendered:
    refs = _all_refs(ctx)
    runs = [(run, *_search(run)) for run in _runs(ctx, "search")]
    envs = [e for e in dict.fromkeys(r.env for r, _, _ in runs) if e not in THESIS_ENVS]
    panels = []
    for env in [*envs, *THESIS_ENVS]:
        series = []
        for run, _, rows in runs:
            if run.env == env:
                pts = [
                    (float(row["epoch"]), row["max_value"]) for row in rows if row["max_value"] is not None
                ]
                series.append(Series(run.label, [x for x, _ in pts], [y for _, y in pts]))
        measured_here = bool(series)
        for key in SEARCH_MODELS if env in THESIS_ENVS else ():
            pts_ref = [(t, refs[k]) for t in range(10) if (k := f"fig4_6/{env}/{key}/epoch_{t}") in refs]
            if pts_ref:
                series.append(
                    Series(
                        MODELS[key],
                        [float(t) for t, _ in pts_ref],
                        [r.value for _, r in pts_ref],
                        reference=True,
                        source=_src(*(r for _, r in pts_ref)),
                    )
                )
        what = "máxima recompensa (1/pérdida)" if env == "nanogpt" else "máxima exactitud"
        title = f"{what} por época ({_env_label(env)})" + ("" if measured_here else ": solo memoria")
        panels.append(Panel(title, "época", _value_label(env), series))

    table = Report("Mejor idea de toda la búsqueda (§4.5.2)")
    text_refs = {
        ("grpo", "claude_4_5_sonnet"): "text/grpo/sonnet_best_accuracy",
        ("nanogpt", "claude_4_5_opus"): "text/nanogpt/opus_min_loss",
    }
    used: set[str] = set()
    notes = []
    for run, records, rows in runs:
        metric = _metric(run.env)
        best_rec = max(
            (r for r in records if r.get("value") is not None), key=lambda r: r["value"], default=None
        )
        ref_key = text_refs.get((run.env, run.model_key or "")) if run.thesis_env else None
        used.add(ref_key or "")
        value = (
            None
            if best_rec is None
            else float(
                best_rec["metric"]
                if best_rec.get("metric") is not None
                else metric.from_value(best_rec["value"])
            )
        )
        epoch = "—" if best_rec is None else best_rec["epoch"]
        if run.env == "grpo":
            table.add(
                f"GRPO · {run.label}: mejor exactitud (época {epoch})",
                measured(_pct(value), "%"),
                refs.get(ref_key or ""),
            )
        else:
            table.add(
                f"{_env_label(run.env)} · {run.label}: mejor {_metric_label(run.env)} (época {epoch})",
                measured(value),
                refs.get(ref_key or ""),
            )
        cum = "; ".join(_num(r["best_so_far"]) for r in rows)
        comp = "; ".join(_num(_pct(r["completion_rate"])) for r in rows)
        notes.append(
            f"{run.label} ({_env_label(run.env)}, {len(records)} ideas en {len(rows)} épocas): mejor acumulado "
            f"por época = {cum}; tasa de finalización por época = {comp} %."
        )
    for (env, key), ref_key in text_refs.items():
        if ref_key not in used:
            label = "mejor exactitud" if env == "grpo" else "mínima pérdida de validación"
            table.add(f"{ENV_LABEL[env]} · {MODELS[key]}: {label}", None, refs[ref_key])
    notes += [
        "La Fig. 4.6 representa el máximo dentro de cada época, que no es monótono (D-RES-12); el mejor "
        "acumulado va en estas notas. En nanoGPT, value = 1/pérdida (L2959–2962, D-RES-2).",
        "Curvas de la memoria leídas de la geometría vectorial de la figura (aproximadas; ±0,002 en exactitud). "
        "El texto da 69,4 % de Claude-4.5-Sonnet en la época 2 (GRPO, L3349–3351) y 3,1407 de Claude-4.5-Opus en "
        "la época 9 (nanoGPT, L3352–3353).",
    ]
    if envs:
        notes.append(
            "El entorno `toy` no tiene equivalente en la memoria: su curva va en un panel propio; los paneles "
            "«solo memoria» muestran las búsquedas de la memoria en nanoGPT y GRPO."
        )
    data = {
        "runs": [
            {"path": r.path.as_posix(), "env": r.env, "ideator": r.ideator, "per_epoch": rows}
            for r, _, rows in runs
        ]
    }
    return Rendered(tables=[table], panels=panels, notes=notes, data=data)


# --------------------------------------------------------------------------- Fig. 4.7
@extractor("fig4_7")
def fig4_7(ctx: Context) -> Rendered:
    refs = _all_refs(ctx)
    searches, pools = _runs(ctx, "search"), _runs(ctx, "best-of-n")
    if len(searches) != 1 or len(pools) != 1:
        raise NotAvailable("Fig. 4.7 compares one search run with one best-of-N run")
    srun, brun = searches[0], pools[0]
    budgets = sorted(int(b) for b in dig(brun.cfg, "best_of_n", "budgets"))
    if not budgets:
        raise NotAvailable(f"{brun.path.as_posix()}: best_of_n.budgets is empty (no budget curve)")
    batch = int(dig(srun.cfg, "search", "batch_size"))
    epochs, pool = srun.records("search"), brun.records("best_of_n")[0]
    points: list[dict[str, Any]] = []
    for b in budgets:
        t = b // batch - 1
        if b % batch or t < 0:
            raise NotAvailable(f"budget {b} is not a multiple of the search batch size {batch}")
        if t >= len(epochs):
            raise NotAvailable(f"budget {b} needs search epoch {t}; the search has {len(epochs)} epochs")
        if len(pool) < b:
            raise NotAvailable(f"budget {b} needs {b} best-of-N ideas; the pool has {len(pool)}")
        points.append(
            {
                "budget": b,
                "epoch": t,
                "best_of_n": _best(_values(pool[:b])),
                "search_best_so_far": _best(_values(r for e in epochs[: t + 1] for r in e)),
                "search_epoch_max": _best(_values(epochs[t])),
            }
        )

    def curve(label: str, key: str) -> Series:
        pts = [(float(p["epoch"]), p[key]) for p in points if p[key] is not None]
        return Series(label, [x for x, _ in pts], [y for _, y in pts])

    measured_series = [
        curve(f"best-of-N ({brun.label})", "best_of_n"),
        curve(f"búsqueda: mejor acumulado ({srun.label})", "search_best_so_far"),
        curve(f"búsqueda: máximo de la época ({srun.label})", "search_epoch_max"),
    ]
    ref_series = []
    for name, key in (("Best-of-N, GPT-5", "best_of_n"), ("Búsqueda, GPT-5", "search")):
        pts_ref = [(i, refs[k]) for i, b in enumerate((80, 160, 240)) if (k := f"fig4_7/{key}/{b}") in refs]
        ref_series.append(
            Series(
                name,
                [float(i) for i, _ in pts_ref],
                [r.value for _, r in pts_ref],
                reference=True,
                source=_src(*(r for _, r in pts_ref)),
            )
        )
    xlabel = f"época t (presupuesto N = {batch}·(t + 1))"
    if srun.env == "nanogpt":
        panels = [
            Panel(
                "Best-of-N frente a búsqueda (nanoGPT)",
                xlabel,
                _value_label("nanogpt"),
                [*measured_series, *ref_series],
            )
        ]
    else:
        panels = [
            Panel(
                f"Best-of-N frente a búsqueda ({_env_label(srun.env)})",
                xlabel,
                _value_label(srun.env),
                measured_series,
            ),
            Panel(
                "Best-of-N frente a búsqueda (nanoGPT): solo memoria",
                "época t (N = 80·(t + 1))",
                _value_label("nanogpt"),
                ref_series,
            ),
        ]
    table = Report("Mejor value con el mismo presupuesto de ideas (Fig. 4.7)")
    for p in points:
        same = srun.env == "nanogpt"
        prefix = f"{_env_label(srun.env)} · N = {p['budget']} (época {p['epoch']})"
        table.add(
            f"{prefix}: best-of-N",
            measured(p["best_of_n"]),
            refs.get(f"fig4_7/best_of_n/{p['budget']}") if same else None,
        )
        table.add(
            f"{prefix}: búsqueda, mejor acumulado",
            measured(p["search_best_so_far"]),
            refs.get(f"fig4_7/search/{p['budget']}") if same else None,
        )
    if srun.env != "nanogpt":
        for i, b in enumerate((80, 160, 240)):
            for key, what in (("best_of_n", "best-of-N"), ("search", "búsqueda")):
                if (k := f"fig4_7/{key}/{b}") in refs:
                    table.add(f"nanoGPT · GPT-5 · N = {b} (época {i}): {what}", None, refs[k])
    notes = [
        "Mismo presupuesto de muestreo (§4.5.3, L3375–3381): la época t de la búsqueda ha muestreado "
        f"{batch}·(t + 1) ideas, y best-of-N usa las primeras N de un único pool (DECISIONS D-RES-18).",
        "La memoria compara las 3 primeras épocas de la búsqueda con GPT-5 (lote 80) con best-of-N para N ∈ "
        "{80, 160, 240}. Sus valores de «búsqueda» coinciden con el máximo por época de la Fig. 4.6, que en esas "
        "épocas es también el mejor acumulado; aquí se dibujan las dos curvas medidas.",
        "Valores de la memoria leídos de la geometría vectorial de la Fig. 4.7 (aproximados).",
    ]
    if all(p["search_best_so_far"] == p["search_epoch_max"] for p in points):
        notes.append(
            "Aquí las dos curvas medidas de la búsqueda coinciden: cada época mejora a las anteriores."
        )
    if srun.ideator != brun.ideator:
        notes.append(
            f"Aviso: la búsqueda usa {srun.ideator} y best-of-N {brun.ideator}; la memoria usa GPT-5 en ambos."
        )
    if srun.env != "nanogpt":
        notes.append(
            f"El entorno `{srun.env}` no tiene equivalente en la memoria; la curva de la memoria (nanoGPT, "
            "GPT-5) va en un panel aparte."
        )
    return Rendered(tables=[table], panels=panels, notes=notes, data={"points": points})


# --------------------------------------------------------------------------- Table 4.1
def _baseline(run_dir: Path, key: str = "value") -> float | None:
    """The baseline measured by ``csia researcher baseline`` (``baseline.json``), if it ran and succeeded."""
    path = run_dir / "baseline.json"
    if not path.exists():
        return None
    data = read_json(path)
    return None if data.get(key) is None else float(data[key])


def _ttt_file(run_dirs: list[Path], work: Path, which: str) -> Path:
    """``time_to_target_<which>.json``: written by ``researcher time-to-target`` in the nanoGPT run directory
    (D-RES-26); a copy left in the result's working directory is also accepted."""
    for d in run_dirs:
        if (d / f"time_to_target_{which}.json").exists():
            return d / f"time_to_target_{which}.json"
    return work / f"time_to_target_{which}.json"


def _minutes(path: Path) -> tuple[float | None, str]:
    """``training_time_to_target_min`` of a ``time_to_target.json`` (envs/nanogpt/protected, N-7)."""
    if not path.exists():
        return None, ""
    data = read_json(path)
    if not data.get("reached"):
        return None, f"`{path.name}`: no alcanzó la pérdida objetivo {data.get('target')}"
    return float(data["training_time_to_target_min"]), f"`{path.name}`: objetivo {data.get('target')}"


@extractor("tab4_1")
def tab4_1(ctx: Context) -> Rendered:
    refs = _all_refs(ctx)
    runs = [(run, *_search(run)) for run in _runs(ctx, "search")]
    table = Report("Resultados principales (Tabla 4.1)")
    notes: list[str] = []
    best: dict[str, tuple[float, Run, int]] = {}
    for run, records, _ in runs:
        for r in records:
            if r.get("value") is not None and (run.env not in best or r["value"] > best[run.env][0]):
                best[run.env] = (float(r["value"]), run, int(r["epoch"]))
    for env in dict.fromkeys(r.env for r, _, _ in runs):
        if env in THESIS_ENVS:
            continue
        run_path = next(r for r, _, _ in runs if r.env == env).path
        measured_beta = _baseline(run_path)
        if measured_beta is not None:
            table.add(f"{_env_label(env)}: línea base β (`researcher baseline`)", measured(measured_beta))
        else:
            meta = read_json(run_path / "search" / "search.json")
            table.add(
                f"{_env_label(env)}: línea base β (constante del entorno, D-RES-20; sin `researcher baseline`)",
                measured(meta.get("beta")),
            )
        b = best.get(env)
        table.add(f"{_env_label(env)}: búsqueda guiada por ejecución, mejor exactitud", measured(b and b[0]))
    grpo = best.get("grpo")
    grpo_dirs = [r.path for r, _, _ in runs if r.env == "grpo"]
    grpo_base = _baseline(grpo_dirs[0]) if grpo_dirs else None
    table.add(
        "GRPO: línea base, exactitud en MATH (`researcher baseline`)",
        measured(_pct(grpo_base), "%"),
        refs["table4_1/grpo/baseline"],
    )
    table.add(
        "GRPO: búsqueda guiada por ejecución, mejor exactitud",
        measured(_pct(grpo and grpo[0]), "%"),
        refs["table4_1/grpo/search"],
    )
    table.add("GRPO: mejor experto humano (CS336)", None, refs["table4_1/grpo/best_human"])
    nano_dirs = [r.path for r, _, _ in runs if r.env == "nanogpt"]
    base_min, base_note = _minutes(_ttt_file(nano_dirs, ctx.work, "baseline"))
    search_min, search_note = _minutes(_ttt_file(nano_dirs, ctx.work, "search"))
    table.add(
        "nanoGPT: línea base, minutos hasta 3,28 en 8×H100",
        measured(base_min, " min"),
        refs["table4_1/nanogpt/baseline_minutes"],
    )
    table.add(
        "nanoGPT: búsqueda guiada por ejecución, minutos hasta 3,28 en 8×H100",
        measured(search_min, " min"),
        refs["table4_1/nanogpt/search_minutes"],
    )
    table.add(
        "nanoGPT: mejor experto humano (modded-nanogpt, dic. 2025)",
        None,
        refs["table4_1/nanogpt/best_human_minutes"],
    )
    nano = best.get("nanogpt")
    table.add(
        "nanoGPT: búsqueda, mínima pérdida de validación con 25 min (la métrica que optimiza la búsqueda)",
        measured(None if nano is None else 1.0 / nano[0]),
        refs["text/nanogpt/opus_min_loss"],
    )
    nano_base = _baseline(nano_dirs[0], key="metric") if nano_dirs else None
    table.add(
        "nanoGPT: línea base, pérdida de validación con 25 min (`researcher baseline`)",
        measured(nano_base),
        refs["baseline/nanogpt/val_loss"],
    )
    for env, (value, run, epoch) in best.items():
        notes.append(f"Mejor idea en {_env_label(env)}: {run.label}, época {epoch}, value = {_num(value)}.")
    notes += [n for n in (base_note, search_note) if n]
    notes += [
        "Lo que mide nuestra métrica de nanoGPT: value = 1/pérdida de validación tras 25 minutos fijos de "
        "entrenamiento (L2959–2964, D-RES-2), calculada por el evaluador protegido token a token con "
        "hiperparámetros congelados (L2970–2978, D-RES-8 y D-RES-24). La Tabla 4.1 da otra cosa: los minutos de "
        "entrenamiento hasta llegar a 3,28 en 8×H100, medidos solo para la mejor solución (L2967–2969, "
        "L3354–3357). Por eso la fila «mínima pérdida con 25 min» se compara con el 3,1407 del texto, no con los "
        "19,7 min.",
        "Los minutos se miden aparte, en 8×H100, con `csia researcher time-to-target --of best|baseline`, que "
        "ejecuta `envs/nanogpt/protected/time_to_target.sh` en dos sandboxes (N-7, D-RES-26) y escribe "
        "`time_to_target_{search,baseline}.json` en el directorio de la búsqueda de nanoGPT.",
        "[REVISAR] β = 3,255 se midió en un hardware que la memoria no indica; en 8×H100 el calendario de "
        "24.576 pasos necesita ~35,9 min, así que el tope de 25 min lo trunca y la pérdida de la línea base a "
        "25 min será peor (N-9). El evaluador ejecuta el código del candidato; el riesgo residual está en N-5.",
        "[REVISAR] GRPO: el value es el máximo, sobre ≤ 5 checkpoints, de la exactitud en MATH test (G-1, "
        "D-RES-7), muestreada con T = 1,0 (G-4), con presupuesto de 2 h (D-RES-6, G-9) y dos opciones de "
        "`run_job.sh` que la memoria no muestra (G-7). La línea base 0,480 es la de la memoria: la búsqueda la "
        "usa como β; `csia researcher baseline` la vuelve a medir en tu hardware.",
    ]
    if any(not r.thesis_env for r, _, _ in runs):
        notes.append(
            "El entorno `toy` no tiene equivalente en la memoria: sus filas no se comparan con ninguna "
            "referencia; las filas de GRPO y nanoGPT quedan «no medido» a esta escala."
        )
    data = {
        "best": {env: {"value": v, "run": r.path.as_posix(), "epoch": e} for env, (v, r, e) in best.items()},
        "time_to_target_min": {"baseline": base_min, "search": search_min},
    }
    return Rendered(tables=[table], notes=notes, data=data)


# --------------------------------------------------------------------------- Table 4.2
@extractor("tab4_2")
def tab4_2(ctx: Context) -> Rendered:
    from csia.researcher.analysis.classify import category_table

    refs = _all_refs(ctx)
    table = Report("Ideas de hiperparámetros frente a algorítmicas en toda la búsqueda (Tabla 4.2)")
    notes: list[str] = []
    measured_keys: set[str] = set()
    data: dict[str, Any] = {}
    for run in sorted(_runs(ctx, "analyze"), key=_thesis_order):
        path = run.path / "reports" / "trajectories.jsonl"
        if not path.exists():
            raise NotAvailable(f"{path.as_posix()} not found: run `csia researcher analyze` first")
        recs = [r for r in read_jsonl(path) if r.get("source") == "search"]
        if not recs or not any("category" in r for r in recs):
            raise NotAvailable(
                f"{path.as_posix()} has no classified search ideas (analysis.classify = false?)"
            )
        cats = category_table(recs, _metric(run.env).direction)
        pct = run.env == "grpo"  # the thesis reports GRPO accuracies in %, nanoGPT losses as they are
        base = f"table4_2/{run.env}/{run.model_key}"
        for cat, name in CATEGORIES.items():
            row = cats[cat]
            for stat, label, value, unit in (
                ("share", "proporción", _pct(row["share"]), "%"),
                (
                    "mean",
                    "media",
                    _pct(row["mean_metric"]) if pct else row["mean_metric"],
                    "%" if pct else "",
                ),
                (
                    "best",
                    "mejor",
                    _pct(row["best_metric"]) if pct else row["best_metric"],
                    "%" if pct else "",
                ),
            ):
                key = f"{base}/{cat}/{stat}"
                measured_keys.add(key)
                table.add(
                    f"{_env_label(run.env)} · {run.label} · {name}: {label}",
                    measured(value, unit),
                    refs.get(key) if run.thesis_env else None,
                )
        notes.append(
            f"{run.label} ({_env_label(run.env)}): {len(recs)} ideas de la búsqueda; "
            f"{cats['hyperparameter']['n']} de hiperparámetros, {cats['algorithmic']['n']} algorítmicas, "
            f"{cats['unclassified']['n']} sin clasificar. Media y mejor sobre las ejecutadas con éxito, en "
            f"{_metric_label(run.env)}."
        )
        data[run.path.as_posix()] = {"env": run.env, "ideator": run.ideator, "table": cats}
    for env in ("grpo", "nanogpt"):
        for model in TAB42_MODELS:
            for cat, name in CATEGORIES.items():
                for stat, label in (("share", "proporción"), ("mean", "media"), ("best", "mejor")):
                    key = f"table4_2/{env}/{model}/{cat}/{stat}"
                    if key in refs and key not in measured_keys:
                        table.add(f"{ENV_LABEL[env]} · {MODELS[model]} · {name}: {label}", None, refs[key])
    notes += [
        "La memoria clasifica todas las ideas de la búsqueda (N = 500 en GRPO y 800 en nanoGPT, L3324) con un "
        "juez LLM que no identifica (L3412–3415); el prompt `classify_v1` y el modelo juez son nuestros "
        "(D-RES-21, D-RES-13). Solo cuentan las ideas de `search`; las de best-of-N que `analyze` también "
        "clasifica se excluyen.",
        "En la escala smoke el juez es `MockLLM`, que llama «hiperparámetro» a toda idea que solo cambia "
        "opciones del lanzador (`researcher/mock.py`): la proporción mide el catálogo del mock, no a un modelo.",
    ]
    return Rendered(tables=[table], notes=notes, data=data)


# --------------------------------------------------------------------------- Fig. C.1
@extractor("figC_1")
def fig_c1(ctx: Context) -> Rendered:
    refs = _all_refs(ctx)
    runs = []
    for run in _runs(ctx, "rl"):
        stats: list[dict[str, Any]] = []
        for t, recs in enumerate(_epochs(run.path / "rl", "rl_epoch")):
            rewards = [float(r["reward"]) for r in recs] or [0.0]  # rl/grpo.py _stats
            stats.append({"epoch": t, "mean": mean(rewards), "max": max(rewards), "n": len(recs)})
        runs.append((run, stats))
    envs = [e for e in dict.fromkeys(r.env for r, _ in runs) if e not in THESIS_ENVS]
    panels = []
    stat_label = {"mean": "recompensa media", "max": "recompensa máxima"}
    for stat in ("mean", "max"):  # Fig. C.1: average reward on the upper row, max reward on the lower row
        for env in [*envs, "grpo", "nanogpt"]:
            series = [
                Series(run.label, [float(s["epoch"]) for s in st], [s[stat] for s in st])
                for run, st in runs
                if run.env == env
            ]
            measured_here = bool(series)
            if env in THESIS_ENVS:
                fig = sorted(
                    (int(k.rsplit("_", 1)[1]), v)
                    for k, v in refs.items()
                    if k.startswith(f"figC_1/{env}/{stat}_reward/epoch_")
                )
                if fig:
                    series.append(
                        Series(
                            "Fig. C.1",
                            [float(t) for t, _ in fig],
                            [v.value for _, v in fig],
                            reference=True,
                            source=_src(*(v for _, v in fig)),
                        )
                    )
                start, end = (
                    refs.get(f"textC_2/{env}/{stat}_reward/start"),
                    refs.get(f"textC_2/{env}/{stat}_reward/end"),
                )
                if start is not None and end is not None:
                    x_end = 40.0 if env == "grpo" else 68.0  # "after 40 / 68 epochs" (L7157–7161)
                    series.append(
                        Series(
                            "texto de C.2.2",
                            [0.0, x_end],
                            [start.value, end.value],
                            reference=True,
                            source=_src(start, end),
                        )
                    )
            if series:
                title = f"{stat_label[stat]} por época ({_env_label(env)})" + (
                    "" if measured_here else ": solo memoria"
                )
                panels.append(Panel(title, "época", "recompensa", series))
    table = Report("Recompensa del RL por época (Fig. C.1)")
    for run, st in runs:
        first, last = st[0], st[-1]
        for ep, which in ((first, "primera"), (last, "última")):
            for stat in ("mean", "max"):
                key = "start" if ep is first else "end"
                ref = refs.get(f"textC_2/{run.env}/{stat}_reward/{key}") if run.thesis_env else None
                table.add(
                    f"{_env_label(run.env)} · {run.label}: {stat_label[stat]}, {which} época ({ep['epoch']})",
                    measured(ep[stat]),
                    ref,
                )
    notes = [
        "Recompensa = exactitud (GRPO) o 1/pérdida (nanoGPT), y 0 si la ejecución falla o el rollout no trae "
        "una idea analizable (App. C.2.1, L7142–7150; D-RES-19). Media y máximo sobre los rollouts de cada época.",
        "La Fig. C.1 y el texto de C.2.2 no coinciden (D-RES-14): el texto da 0,253 → 0,343 (GRPO) y "
        "0,194 → 0,246 (nanoGPT) (L7157–7161); la figura, ~0,277 → 0,360 (GRPO) y, en nanoGPT, un eje de 0,2875 a 0,3057. Se dibujan "
        "las dos. La máxima de GRPO fluctúa entre 0,500 y 0,542 sin tendencia; para la máxima de nanoGPT no hay "
        "valores transcritos.",
        "«Después de 40 / 68 épocas» se dibuja en x = 40 / 68; con `rl.epochs` = 40 / 68 la última época medida "
        "es la 39 / 67.",
    ]
    if envs:
        notes.append(
            "El entorno `toy` no tiene equivalente en la memoria, y su política es la simulada (`rl.backend = "
            "mock`, una categórica sobre el catálogo del mock): sus curvas solo prueban la cadena. Los paneles "
            "«solo memoria» muestran GRPO y nanoGPT."
        )
    data = {"runs": [{"path": r.path.as_posix(), "env": r.env, "epochs": st} for r, st in runs]}
    return Rendered(tables=[table], panels=panels, notes=notes, data=data)
