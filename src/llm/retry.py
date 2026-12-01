"""Retry with exponential backoff (+ jitter), honoring the server's Retry-After header."""
from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

log = logging.getLogger(__name__)
T = TypeVar("T")


def retry_after(err: Exception) -> float | None:
    resp = getattr(err, "response", None)
    try:
        return float(resp.headers.get("retry-after")) if resp is not None else None
    except (TypeError, ValueError, AttributeError):
        return None


def with_backoff(
    fn: Callable[[], T],
    retryable: tuple[type[Exception], ...],
    label: str,
    retries: int = 5,
    base: float = 2.0,
    cap: float = 60.0,
) -> T:
    for attempt in range(retries + 1):
        try:
            return fn()
        except retryable as e:
            if attempt == retries:
                raise
            wait = retry_after(e) or min(cap, base * 2**attempt) + random.uniform(0, 1)
            log.warning("%s %s, retrying in %.1fs (attempt %d/%d)", label, type(e).__name__, wait, attempt + 1, retries)
            time.sleep(wait)
    raise AssertionError("unreachable")
