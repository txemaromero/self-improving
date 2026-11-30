"""Search metrics (§4.3, §4.5; DECISIONS D-RES-12).

* completion rate: fraction of ideas with a valid (non-None, finite) value (L3072);
* average and best performance over the executed ideas (L3073–3076);
* Fig. 4.6 plots the **maximum within each epoch** (non-monotone), so both the per-epoch maximum and the
  running best are reported.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import mean
from typing import Any


def _values(records: Sequence[dict[str, Any]], key: str = "value") -> list[float]:
    out = []
    for r in records:
        v = r.get(key)
        if r.get("value") is not None and v is not None and math.isfinite(float(v)):
            out.append(float(v))
    return out


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    vals = _values(records)
    metrics = _values(records, "metric")
    n = len(records)
    return {
        "n": n,
        "completed": len(vals),
        "completion_rate": len(vals) / n if n else None,
        "mean_value": mean(vals) if vals else None,
        "best_value": max(vals) if vals else None,
        "mean_metric": mean(metrics) if metrics else None,
        "metrics": metrics,
    }


def best_metric(records: Sequence[dict[str, Any]], direction: str) -> float | None:
    m = _values(records, "metric")
    if not m:
        return None
    return max(m) if direction == "max" else min(m)


def per_epoch(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-epoch completion, mean and maximum value, and the running best (Fig. 4.6)."""
    epochs = sorted({int(r["epoch"]) for r in records})
    out = []
    best: float | None = None
    for t in epochs:
        recs = [r for r in records if int(r["epoch"]) == t]
        s = summarize(recs)
        if s["best_value"] is not None:
            best = s["best_value"] if best is None else max(best, s["best_value"])
        kinds = {k: sum(r.get("kind") == k for r in recs) for k in ("initial", "exploit", "explore")}
        out.append(
            {
                "epoch": t,
                "a": recs[0].get("a") if recs else None,
                **kinds,
                "completion_rate": s["completion_rate"],
                "mean_value": s["mean_value"],
                "max_value": s["best_value"],
                "best_so_far": best,
            }
        )
    return out


def failure_reasons(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in records:
        if r.get("value") is None:
            key = str(r.get("reason") or r.get("status") or "failed")
            out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
