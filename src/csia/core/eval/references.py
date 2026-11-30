"""Reference values from the thesis and reports that keep them apart from measured values.

Generated reports contain only metrics actually measured, next to the thesis' values
clearly labelled as references. A :class:`Report` has two separate columns, and a reference can never
be written into the *measured* column (it is a different type).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from csia.core.config.loader import yaml_load


@dataclass(frozen=True)
class ReferenceValue:
    key: str
    value: float
    source: str  # e.g. "§2.4.2, Table 2.2" — always cite where the number comes from
    unit: str = ""
    note: str = ""


@dataclass(frozen=True)
class Measured:
    value: float
    unit: str = ""
    ci: tuple[float, float] | None = None
    n: int | None = None


def load_references(path: str | Path) -> dict[str, ReferenceValue]:
    """YAML: ``{key: {value: 56.22, source: "§2.4.2", unit: "%", note: "..."}}``."""
    with Path(path).open(encoding="utf-8") as fh:
        data: dict[str, Any] = yaml_load(fh.read()) or {}
    out: dict[str, ReferenceValue] = {}
    for key, item in data.items():
        if "source" not in item or not str(item["source"]).strip():
            raise ValueError(f"reference {key!r} has no source citation")
        out[key] = ReferenceValue(
            key=key,
            value=float(item["value"]),
            source=str(item["source"]),
            unit=str(item.get("unit", "")),
            note=str(item.get("note", "")),
        )
    return out


@dataclass
class Report:
    title: str
    rows: list[tuple[str, Measured | None, ReferenceValue | None]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def add(self, label: str, measured: Measured | None, reference: ReferenceValue | None = None) -> None:
        if measured is not None and not isinstance(measured, Measured):
            raise TypeError(
                "measured must be a Measured instance (references belong in the reference column)"
            )
        if reference is not None and not isinstance(reference, ReferenceValue):
            raise TypeError("reference must be a ReferenceValue")
        self.rows.append((label, measured, reference))

    def to_markdown(self) -> str:
        lines = [
            f"## {self.title}",
            "",
            "| Métrica | Medido | Referencia (memoria) | Fuente |",
            "|---|---|---|---|",
        ]
        for label, m, r in self.rows:
            if m is None:
                mtxt = "no medido"
            else:
                mtxt = f"{m.value:.4g}{m.unit}"
                if m.ci is not None:
                    mtxt += f" [{m.ci[0]:.4g}, {m.ci[1]:.4g}]"
                if m.n is not None:
                    mtxt += f" (n={m.n})"
            rtxt = "—" if r is None else f"{r.value:.4g}{r.unit}"
            src = "—" if r is None else r.source
            lines.append(f"| {label} | {mtxt} | {rtxt} | {src} |")
        if self.notes:
            lines += ["", *[f"- {n}" for n in self.notes]]
        lines += [
            "",
            "_Los valores de la columna «Referencia» son los publicados en la memoria; no son salidas de "
            "esta ejecución._",
        ]
        return "\n".join(lines) + "\n"
