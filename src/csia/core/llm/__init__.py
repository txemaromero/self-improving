"""Unified LLM client (docs/ARCHITECTURE.md §3.3)."""

from csia.core.llm.backends import (
    DEFAULT_REGISTRY,
    Backend,
    MockBackend,
    MockRegistry,
    MockResponder,
    NonRetryableLLMError,
    RetryableLLMError,
    regex_responder,
)
from csia.core.llm.budget import (
    BudgetExceeded,
    BudgetGuard,
    CostConfirmationRequired,
    CostEstimate,
    Price,
    PriceTable,
    confirm_cost,
)
from csia.core.llm.cache import ResponseCache, cache_key
from csia.core.llm.client import FORBID_REAL_LLM_ENV, LLMClient, RealLLMForbidden, build_backend
from csia.core.llm.ratelimit import AsyncRateLimiter
from csia.core.llm.types import Completion, LLMRequest, Message, Usage, estimate_tokens

__all__ = [
    "DEFAULT_REGISTRY",
    "FORBID_REAL_LLM_ENV",
    "AsyncRateLimiter",
    "Backend",
    "BudgetExceeded",
    "BudgetGuard",
    "Completion",
    "CostConfirmationRequired",
    "CostEstimate",
    "LLMClient",
    "LLMRequest",
    "Message",
    "MockBackend",
    "MockRegistry",
    "MockResponder",
    "NonRetryableLLMError",
    "Price",
    "PriceTable",
    "RealLLMForbidden",
    "ResponseCache",
    "RetryableLLMError",
    "Usage",
    "build_backend",
    "cache_key",
    "confirm_cost",
    "estimate_tokens",
    "regex_responder",
]
