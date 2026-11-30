"""Cost accounting, estimates and a hard spend cap."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from csia.core.config.loader import yaml_load
from csia.core.llm.types import Usage


class BudgetExceeded(RuntimeError):
    """Raised when a request would push spend past the configured cap.

    ``partial_results`` is filled by :meth:`LLMClient.batch` with what completed before the abort.
    """

    def __init__(self, message: str, partial_results: list[Any] | None = None) -> None:
        super().__init__(message)
        self.partial_results = partial_results


class CostConfirmationRequired(RuntimeError):
    """Raised when an estimated cost is above the confirmation threshold and ``--yes`` was not given."""


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, usage: Usage) -> float:
        return (usage.input_tokens * self.input_per_mtok + usage.output_tokens * self.output_per_mtok) / 1e6


@dataclass
class PriceTable:
    """Per-model USD prices per million tokens. Exact match first, then the longest prefix match."""

    prices: dict[str, Price] = field(default_factory=dict)
    as_of: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> PriceTable:
        with Path(path).open(encoding="utf-8") as fh:
            data: dict[str, Any] = yaml_load(fh.read()) or {}
        models = data.get("models", {}) or {}
        prices = {
            str(name): Price(float(p["input_per_mtok"]), float(p["output_per_mtok"]))
            for name, p in models.items()
        }
        as_of = data.get("as_of")
        return cls(prices=prices, as_of=None if as_of is None else str(as_of))

    def get(self, model: str) -> Price | None:
        if model in self.prices:
            return self.prices[model]
        best: tuple[int, Price] | None = None
        for name, price in self.prices.items():
            if model.startswith(name) and (best is None or len(name) > best[0]):
                best = (len(name), price)
        return best[1] if best else None

    def cost(self, model: str, usage: Usage) -> float | None:
        price = self.get(model)
        return None if price is None else price.cost(usage)


@dataclass(frozen=True)
class CostEstimate:
    n_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float | None = 0.0

    def __add__(self, other: CostEstimate) -> CostEstimate:
        usd = None if self.usd is None or other.usd is None else self.usd + other.usd
        return CostEstimate(
            self.n_requests + other.n_requests,
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            usd,
        )

    @classmethod
    def for_requests(
        cls, model: str, n_requests: int, input_tokens: int, output_tokens: int, prices: PriceTable
    ) -> CostEstimate:
        return cls(
            n_requests, input_tokens, output_tokens, prices.cost(model, Usage(input_tokens, output_tokens))
        )

    def render(self) -> str:
        usd = "unknown (no price for this model)" if self.usd is None else f"${self.usd:,.2f}"
        return (
            f"{self.n_requests:,} requests, ~{self.input_tokens:,} input + ~{self.output_tokens:,} "
            f"output tokens, estimated cost {usd}"
        )


def confirm_cost(estimate: CostEstimate, threshold_usd: float, yes: bool) -> None:
    """Refuse to proceed above ``threshold_usd`` (or with an unknown cost) unless ``yes``."""
    if yes:
        return
    if estimate.usd is None and estimate.n_requests > 0:
        raise CostConfirmationRequired(
            f"Cannot price this run ({estimate.render()}). Re-run with --yes to proceed anyway."
        )
    if estimate.usd is not None and estimate.usd > threshold_usd:
        raise CostConfirmationRequired(
            f"Estimated cost {estimate.render()} exceeds the confirmation threshold "
            f"${threshold_usd:,.2f}. Re-run with --yes to proceed, or use --dry-run to inspect the plan."
        )


@dataclass
class _Reservation:
    model: str
    usd: float
    tokens: int


class BudgetGuard:
    """Reserve before calling, commit the real usage after; refuse when the cap would be exceeded."""

    def __init__(
        self,
        prices: PriceTable,
        budget_usd: float | None = None,
        budget_tokens: int | None = None,
    ) -> None:
        self.prices = prices
        self.budget_usd = budget_usd
        self.budget_tokens = budget_tokens
        self.spent_usd = 0.0
        self.spent_tokens = 0
        self._reserved_usd = 0.0
        self._reserved_tokens = 0
        self._lock = threading.Lock()

    def reserve(self, model: str, input_tokens: int, max_output_tokens: int) -> _Reservation:
        usage = Usage(input_tokens, max_output_tokens)
        usd = self.prices.cost(model, usage)
        if usd is None:
            if self.budget_usd is not None:
                raise BudgetExceeded(
                    f"no price for model {model!r}; add it to the pricing file or use a token budget"
                )
            usd = 0.0
        with self._lock:
            if self.budget_usd is not None and self.spent_usd + self._reserved_usd + usd > self.budget_usd:
                raise BudgetExceeded(
                    f"USD budget exhausted: spent ${self.spent_usd:.4f} + reserved ${self._reserved_usd:.4f} "
                    f"+ this request ${usd:.4f} > cap ${self.budget_usd:.4f}"
                )
            if (
                self.budget_tokens is not None
                and self.spent_tokens + self._reserved_tokens + usage.total > self.budget_tokens
            ):
                raise BudgetExceeded(
                    f"token budget exhausted: spent {self.spent_tokens} + reserved {self._reserved_tokens} "
                    f"+ this request {usage.total} > cap {self.budget_tokens}"
                )
            self._reserved_usd += usd
            self._reserved_tokens += usage.total
        return _Reservation(model, usd, usage.total)

    def commit(self, reservation: _Reservation, model: str, usage: Usage) -> float | None:
        cost = self.prices.cost(model, usage)
        with self._lock:
            self._reserved_usd -= reservation.usd
            self._reserved_tokens -= reservation.tokens
            self.spent_usd += cost or 0.0
            self.spent_tokens += usage.total
        return cost

    def release(self, reservation: _Reservation) -> None:
        with self._lock:
            self._reserved_usd -= reservation.usd
            self._reserved_tokens -= reservation.tokens

    def summary(self) -> dict[str, Any]:
        return {
            "spent_usd": round(self.spent_usd, 6),
            "spent_tokens": self.spent_tokens,
            "budget_usd": self.budget_usd,
            "budget_tokens": self.budget_tokens,
        }
