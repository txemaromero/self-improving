"""OpenAI Chat Completions backend; also serves any OpenAI-compatible server (vLLM, TGI)."""

from __future__ import annotations

import os
from typing import Any

from csia.core.llm.backends.base import Backend, NonRetryableLLMError, RetryableLLMError
from csia.core.llm.types import BackendResponse, LLMRequest, Usage


class OpenAIBackend(Backend):
    def __init__(
        self,
        *,
        compatible: bool = False,
        api_key_env: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 600.0,
        send_sampling_params: bool = True,
    ) -> None:
        import openai

        self.name = "openai_compatible" if compatible else "openai"
        self.compatible = compatible
        api_key = os.environ.get(api_key_env) if api_key_env else None
        if compatible and api_key is None:
            api_key = "EMPTY"  # local vLLM/TGI servers usually ignore the key
        self._openai = openai
        self._client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=0
        )
        self.send_sampling_params = send_sampling_params

    async def generate(self, request: LLMRequest) -> BackendResponse:
        assert request.model is not None and request.max_tokens is not None
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.extend({"role": m.role, "content": m.content} for m in request.messages)
        kwargs: dict[str, Any] = {"model": request.model, "messages": messages}
        # Local servers use max_tokens; the OpenAI API uses max_completion_tokens for current models.
        kwargs["max_tokens" if self.compatible else "max_completion_tokens"] = request.max_tokens
        if self.send_sampling_params:
            if request.temperature is not None:
                kwargs["temperature"] = request.temperature
            if request.top_p is not None:
                kwargs["top_p"] = request.top_p
        if request.seed is not None:
            kwargs["seed"] = request.seed
        if request.stop:
            kwargs["stop"] = list(request.stop)

        o = self._openai
        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except (o.RateLimitError, o.InternalServerError, o.APIConnectionError, o.ConflictError) as exc:
            raise RetryableLLMError(f"{type(exc).__name__}: {exc}") from exc
        except o.APIStatusError as exc:
            if exc.status_code in (408, 429) or exc.status_code >= 500:
                raise RetryableLLMError(f"{type(exc).__name__}: {exc}") from exc
            raise NonRetryableLLMError(f"{type(exc).__name__} ({exc.status_code}): {exc}") from exc

        choice = resp.choices[0]
        usage = Usage(
            int(getattr(resp.usage, "prompt_tokens", 0) or 0),
            int(getattr(resp.usage, "completion_tokens", 0) or 0),
        )
        return BackendResponse(
            text=choice.message.content or "",
            usage=usage,
            finish_reason=str(choice.finish_reason or "unknown"),
            model=str(resp.model or request.model),
        )

    async def aclose(self) -> None:
        await self._client.close()
