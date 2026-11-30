"""Reports of the automated researcher: measured values next to the thesis' references.

* search: per-epoch completion, mean and maximum value plus the running best (Fig. 4.6), failure reasons,
  and the best idea; references ``fig4_6/<env>/<model>/epoch_<t>`` when ``reference_model`` is set;
* best-of-N: completion rate, average and best (Fig. 4.3), and the budget curve (Fig. 4.7);
* categories: hyperparameter vs algorithmic share, mean and best (Table 4.2);
* RL: mean and max reward per epoch (Fig. C.1).

Values are in ``value`` units (higher is better) and, where the environment's metric differs (nanoGPT loss),
in metric units as well. ``export_trajectories`` writes every idea with its diff, logs and result as JSONL.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from csia.core.data import write_jsonl
from csia.core.eval import Measured, ReferenceValue, Report
from csia.researcher.env.base import MetricSpec
from csia.researcher.search.metrics import failure_reasons, per_epoch, summarize

REFERENCES = Path(__file__).resolve().parents[1] / "references.yaml"


def _m(v: float | None, unit: str = "") -> Measured | None:
    return None if v is None else Measured(float(v), unit)


def search_report(
    records: Sequence[dict[str, Any]],
    metric: MetricSpec,
    refs: dict[str, ReferenceValue],
    *,
    env_name: str,
    title: str,
    reference_model: str | None = None,
    beta: float | None = None,
) -> Report:
    rep = Report(title)
    for row in per_epoch(records):
        t = row["epoch"]
        ref = refs.get(f"fig4_6/{env_name}/{reference_model}/epoch_{t}") if reference_model else None
        rep.add(f"época {t}: máximo de value (Fig. 4.6)", _m(row["max_value"]), ref)
        rep.add(f"época {t}: mejor acumulado", _m(row["best_so_far"]))
        rep.add(
            f"época {t}: tasa de finalización",
            _m(None if row["completion_rate"] is None else 100 * row["completion_rate"], "%"),
        )
        rep.notes.append(
            f"Época {t}: a = {row['a'] if row['a'] is not None else '—'} %, {row['initial']} iniciales, "
            f"{row['exploit']} de explotación, {row['explore']} de exploración."
        )
    s = summarize(records)
    rep.add(
        "todas las ideas: tasa de finalización",
        _m(None if s["completion_rate"] is None else 100 * s["completion_rate"], "%"),
    )
    rep.add("todas las ideas: value medio de las ejecutadas", _m(s["mean_value"]))
    rep.add("todas las ideas: mejor value", _m(s["best_value"]))
    best = max((r for r in records if r.get("value") is not None), key=lambda r: r["value"], default=None)
    if best is not None:
        if metric.value != "identity" and best.get("metric") is not None:
            rep.add(f"mejor idea: {metric.key}", _m(best["metric"]))
        rep.notes.append(f"Mejor idea (época {best['epoch']}): {best['experiment']}")
    if beta is not None:
        rep.notes.append(f"Línea base β = {beta:.4g} (en unidades de value).")
    reasons = failure_reasons(records)
    if reasons:
        rep.notes.append("Fallos: " + ", ".join(f"{k}: {v}" for k, v in reasons.items()) + ".")
    return rep


def best_of_n_report(
    records: Sequence[dict[str, Any]],
    metric: MetricSpec,
    refs: dict[str, ReferenceValue],
    *,
    env_name: str,
    title: str,
    reference_model: str | None = None,
    budgets: Sequence[int] = (),
    n: int | None = None,
) -> Report:
    """Best-of-N over ``records[:n]`` (all when ``n`` is None); each budget b is the prefix ``records[:b]``
    of the same pool (D-RES-18), so ``records`` must be the whole pool when budgets exceed n."""
    rep = Report(title)
    s = summarize(records if n is None else records[:n])
    key = f"fig4_3/self/{env_name}/{reference_model}" if reference_model else None
    rep.add(
        "tasa de finalización (Fig. 4.3)",
        _m(None if s["completion_rate"] is None else 100 * s["completion_rate"], "%"),
        refs.get(f"{key}/completion") if key else None,
    )
    if metric.value == "identity":
        rep.add(
            "rendimiento medio de las ejecutadas",
            _m(s["mean_value"]),
            refs.get(f"{key}/average") if key else None,
        )
        rep.add("mejor rendimiento", _m(s["best_value"]), refs.get(f"{key}/best") if key else None)
    else:
        rep.add(
            f"{metric.key} media de las ejecutadas",
            _m(s["mean_metric"]),
            refs.get(f"{key}/average") if key else None,
        )
        best_metric = metric.from_value(s["best_value"]) if s["best_value"] is not None else None
        rep.add(f"mejor {metric.key}", _m(best_metric), refs.get(f"{key}/best") if key else None)
    for n in sorted(budgets):
        sub = summarize(records[:n])
        rep.add(
            f"best-of-{n}: mejor value (Fig. 4.7)", _m(sub["best_value"]), refs.get(f"fig4_7/best_of_n/{n}")
        )
    return rep


def category_report(
    table: dict[str, dict[str, Any]],
    *,
    env_name: str,
    title: str,
    reference_model: str | None,
    refs: dict[str, ReferenceValue],
    percent_metric: bool,
) -> Report:
    rep = Report(title)
    k = 100.0 if percent_metric else 1.0
    unit = "%" if percent_metric else ""
    for cat in ("hyperparameter", "algorithmic"):
        row = table[cat]
        base = f"table4_2/{env_name}/{reference_model}/{cat}" if reference_model else None
        rep.add(
            f"{cat}: proporción (Tabla 4.2)",
            _m(None if row["share"] is None else 100 * row["share"], "%"),
            refs.get(f"{base}/share") if base else None,
        )
        rep.add(
            f"{cat}: media",
            _m(None if row["mean_metric"] is None else k * row["mean_metric"], unit),
            refs.get(f"{base}/mean") if base else None,
        )
        rep.add(
            f"{cat}: mejor",
            _m(None if row["best_metric"] is None else k * row["best_metric"], unit),
            refs.get(f"{base}/best") if base else None,
        )
    if table.get("unclassified", {}).get("n"):
        rep.notes.append(f"Sin clasificar (respuesta del juez no analizable): {table['unclassified']['n']}.")
    return rep


def rl_report(stats: Sequence[Any], refs: dict[str, ReferenceValue], *, env_name: str, title: str) -> Report:
    rep = Report(title)
    for s in stats:
        ref_mean = refs.get(f"figC_1/{env_name}/mean_reward/epoch_{s.epoch}")
        rep.add(f"época {s.epoch}: recompensa media (Fig. C.1)", Measured(s.mean_reward), ref_mean)
        rep.add(
            f"época {s.epoch}: recompensa máxima",
            Measured(s.max_reward),
            refs.get(f"figC_1/{env_name}/max_reward/epoch_{s.epoch}"),
        )
    rep.notes.append(
        "La Fig. C.1 y el texto de C.2.2 no coinciden (DECISIONS D-RES-14); se citan las dos fuentes en references.yaml."
    )
    return rep


def export_trajectories(records: Sequence[dict[str, Any]], path: str | Path) -> int:
    """Every idea with its kind, diff, logs, metric and value."""
    return write_jsonl(path, [json.loads(json.dumps(r, default=str)) for r in records])
