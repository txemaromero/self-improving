"""Async token-bucket limiter for requests/minute and tokens/minute."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable


class _Bucket:
    def __init__(self, per_minute: float, now: float) -> None:
        self.rate = per_minute / 60.0  # units per second
        self.capacity = per_minute  # allow bursts of up to one minute of budget
        self.level = per_minute
        self.updated = now

    def refill(self, now: float) -> None:
        self.level = min(self.capacity, self.level + (now - self.updated) * self.rate)
        self.updated = now

    def wait_time(self, amount: float) -> float:
        amount = min(amount, self.capacity)  # an oversized request waits for a full bucket
        deficit = amount - self.level
        return 0.0 if deficit <= 0 else deficit / self.rate

    def take(self, amount: float) -> None:
        self.level -= min(amount, self.capacity)


class AsyncRateLimiter:
    """Blocks until both the request and the token bucket allow the call."""

    def __init__(
        self,
        requests_per_minute: float | None = None,
        tokens_per_minute: float | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        now = clock()
        self._requests = _Bucket(requests_per_minute, now) if requests_per_minute else None
        self._tokens = _Bucket(tokens_per_minute, now) if tokens_per_minute else None
        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        return self._requests is not None or self._tokens is not None

    async def acquire(self, tokens: int = 0) -> None:
        if not self.enabled:
            return
        async with self._lock:
            while True:
                now = self._clock()
                wait = 0.0
                for bucket, amount in ((self._requests, 1.0), (self._tokens, float(tokens))):
                    if bucket is not None:
                        bucket.refill(now)
                        wait = max(wait, bucket.wait_time(amount))
                if wait <= 0:
                    if self._requests is not None:
                        self._requests.take(1.0)
                    if self._tokens is not None:
                        self._tokens.take(float(tokens))
                    return
                await self._sleep(wait)
