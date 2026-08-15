"""LLM client factory + resilient chat call.

The whole "LLM API" is one HTTPS request with JSON; the OpenAI SDK is a thin wrapper.
Because every provider here is OpenAI-compatible, one client class serves all of them --
we only change ``base_url`` and the key.
"""

from __future__ import annotations

import logging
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
    max_retries: int = 4,
    **kwargs: Any,
) -> Any:
    """Call ``chat.completions.create`` with exponential backoff.

    On a free tier you *will* hit rate limits. The fix is engineering, not money:
    wait and retry with a doubling delay (1s, 2s, 4s, 8s). A non-retryable error
    (bad request, auth) is raised immediately -- retrying it would just waste time.
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(**kwargs)
        except _RETRYABLE as exc:
            last_exc = exc
            wait = 2**attempt  # 1, 2, 4, 8 ...
            log.warning("rate/network limit (%s); retrying in %ss", type(exc).__name__, wait)
            time.sleep(wait)
        except APIStatusError as exc:
            # Retry only server-side failures (5xx); surface client errors (4xx) at once.
            if 500 <= exc.status_code < 600:
                last_exc = exc
                wait = 2**attempt
                log.warning("server error %s; retrying in %ss", exc.status_code, wait)
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"LLM call failed after {max_retries} retries") from last_exc
