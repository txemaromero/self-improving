"""Anthropic Messages API backend (official ``anthropic`` SDK, async client).

Notes (docs/DECISIONS.md D-LLM-1):

* The SDK in use (>= 2.0) sends API version ``2026-10-21``, which rejects ``temperature``, ``top_p`` and
  ``top_k`` on every model. We therefore never send them; a non-default value in the config is logged
  once and recorded, and requests sample with the API defaults (temperature 1.0).
* ``seed`` is not supported by the API and is ignored (it still participates in the cache key).
* Retries are done by :class:`csia.core.llm.LLMClient`, so the SDK's own retries are disabled.
* For current models that support it, server-side refusal fallbacks are enabled by default
  (``fallbacks: "default"``); the model that actually served the request is recorded.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from csia.core.llm.backends.base import Backend, NonRetryableLLMError, RetryableLLMError
from csia.core.llm.types import BackendResponse, LLMRequest, Usage

log = logging.getLogger(__name__)

#: Models whose API supports ``fallbacks: "default"`` (beta ``server-side-fallback-2026-07-01``).
_FALLBACK_MODELS = (
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
)
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
#: Above this, use streaming to avoid HTTP timeouts on long generations.
_STREAM_ABOVE_TOKENS = 16_000


class AnthropicBackend(Backend):
    name = "anthropic"

    def __init__(
        self,
        *,
        api_key_env: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 600.0,
        effort: str | None = None,
        fallbacks: bool = True,
    ) -> None:
        import anthropic

        api_key = os.environ.get(api_key_env) if api_key_env else None
        self._anthropic = anthropic
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=0
        )
        self.effort = effort
        self.fallbacks = fallbacks
        self._warned_sampling = False

    def _use_fallbacks(self, model: str) -> bool:
        return self.fallbacks and any(model == m or model.startswith(m + "-") for m in _FALLBACK_MODELS)

    async def generate(self, request: LLMRequest) -> BackendResponse:
        assert request.model is not None and request.max_tokens is not None
        if not self._warned_sampling and (
            (request.temperature is not None and request.temperature != 1.0) or request.top_p is not None
        ):
            log.warning(
                "Anthropic API version 2026-10-21 does not accept temperature/top_p; requested "
                "temperature=%s top_p=%s are ignored (default sampling is used). See DECISIONS D-LLM-1.",
                request.temperature,
                request.top_p,
            )
            self._warned_sampling = True
        kwargs: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
        }
        if request.system:
            kwargs["system"] = request.system
        if request.stop:
            kwargs["stop_sequences"] = list(request.stop)
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}

        a = self._anthropic
        try:
            if self._use_fallbacks(request.model):
                messages_api: Any = self._client.beta.messages
                kwargs.update(betas=[_FALLBACK_BETA], fallbacks="default")
            else:
                messages_api = self._client.messages
            if request.max_tokens > _STREAM_ABOVE_TOKENS:
                async with messages_api.stream(**kwargs) as stream:
                    msg = await stream.get_final_message()
            else:
                msg = await messages_api.create(**kwargs)
        except (a.RateLimitError, a.InternalServerError, a.APIConnectionError) as exc:
            raise RetryableLLMError(f"{type(exc).__name__}: {exc}") from exc
        except (a.RequestTimeoutError, a.ConflictError) as exc:
            raise RetryableLLMError(f"{type(exc).__name__}: {exc}") from exc
        except a.APIStatusError as exc:
            raise NonRetryableLLMError(f"{type(exc).__name__} ({exc.status_code}): {exc}") from exc

        text = "".join(block.text for block in msg.content if getattr(block, "type", None) == "text")
        usage = Usage(int(msg.usage.input_tokens or 0), int(msg.usage.output_tokens or 0))
        return BackendResponse(
            text=text,
            usage=usage,
            finish_reason=str(msg.stop_reason or "unknown"),
            model=str(getattr(msg, "model", request.model)),
        )

    async def aclose(self) -> None:
        await self._client.close()
