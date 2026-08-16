"""LLM client factory + resilient chat call.

The whole "LLM API" is one HTTPS request with JSON; the OpenAI SDK is a thin wrapper.
Because every provider here is OpenAI-compatible, one client class serves all of them --
we only change ``base_url`` and the key.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from .config import Settings

log = logging.getLogger("codeseek")

# Errors that are worth retrying: transient network / rate-limit / 5xx conditions.
_RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError)
_MAX_BACKOFF = 45  # cap a single wait; free-tier quotas usually reset within a minute


def _retry_wait(exc: Exception, attempt: int) -> float:
    """How long to wait before retry: honor the server's hint, else exponential.

    Free tiers reset on a per-minute window, so a fixed 1/2/4/8s backoff often isn't
    enough. Providers advertise the real delay -- Gemini returns ``retryDelay: "27s"`` in
    the 429 body, others send a ``Retry-After`` header -- so we use that when present.
    """
    response = getattr(exc, "response", None)
    if response is not None:
        header = response.headers.get("retry-after")
        if header:
            try:
                return min(float(header), _MAX_BACKOFF)
            except ValueError:
                pass
        try:
            match = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', response.text)
            if match:
                return min(float(match.group(1)) + 1, _MAX_BACKOFF)
        except Exception:  # noqa: BLE001 -- body parsing is best-effort
            pass
    return min(2**attempt, _MAX_BACKOFF)  # 1, 2, 4, 8, 16, 32 ...


def build_client(settings: Settings) -> OpenAI:
    """Create an OpenAI-compatible client pointed at the configured provider."""
    return OpenAI(
        base_url=settings.provider.base_url,
        api_key=settings.api_key,
        timeout=settings.request_timeout,
        max_retries=0,  # we do our own retry with visible backoff below
    )


def chat_with_retry(
    client: OpenAI,
    *,
    max_retries: int = 6,
    **kwargs: Any,
) -> Any:
    """Call ``chat.completions.create`` with backoff that respects the server's hint.

    On a free tier you *will* hit rate limits. The fix is engineering, not money: wait
    and retry, honoring the provider's advertised delay (see :func:`_retry_wait`). A
    non-retryable error (bad request, auth) is raised immediately -- retrying it would
    just waste time.
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(**kwargs)
        except _RETRYABLE as exc:
            last_exc = exc
            wait = _retry_wait(exc, attempt)
            log.warning("rate/network limit (%s); retrying in %.0fs", type(exc).__name__, wait)
            time.sleep(wait)
        except APIStatusError as exc:
            # Retry only server-side failures (5xx); surface client errors (4xx) at once.
            if 500 <= exc.status_code < 600:
                last_exc = exc
                wait = _retry_wait(exc, attempt)
                log.warning("server error %s; retrying in %.0fs", exc.status_code, wait)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"LLM call failed after {max_retries} retries") from last_exc
