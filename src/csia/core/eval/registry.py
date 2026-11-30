"""A small benchmark registry: name → (loader, formatter, parser, scorer)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

Example = dict[str, Any]


@dataclass(frozen=True)
class Benchmark:
    name: str
    load: Callable[..., Iterable[Example]]
    format_prompt: Callable[[Example], str]
    parse: Callable[[str], Any]
    score: Callable[[Any, Example], float]
    description: str = ""


_REGISTRY: dict[str, Benchmark] = {}


def register_benchmark(bench: Benchmark) -> Benchmark:
    _REGISTRY[bench.name] = bench
    return bench


def get_benchmark(name: str) -> Benchmark:
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown benchmark {name!r}; registered: {sorted(_REGISTRY)}") from exc


def list_benchmarks() -> list[str]:
    return sorted(_REGISTRY)
