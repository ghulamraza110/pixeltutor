"""Primary LLM with automatic fallback (e.g. GLM first, Groq if GLM fails)."""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator

from src.llm.base import VisionLLM

log = logging.getLogger(__name__)


class FallbackLLM(VisionLLM):
    """Tries `primary`; on any error switches to `secondary`.

    After a primary failure the primary is skipped for `cooldown` seconds (a simple circuit breaker),
    so an overloaded free tier doesn't add its retry delay to every request.

    Streaming: falls back only if the primary fails before its first chunk, so the user never sees
    a half answer from one model followed by a full answer from the other.
    """

    def __init__(self, primary: VisionLLM, secondary: VisionLLM, cooldown: float = 120.0):
        # Use the stricter image cap so the Tutor's citations stay valid whichever model answers.
        super().__init__(min(primary.max_images, secondary.max_images), primary.image_max_side)
        primary.max_images = secondary.max_images = self.max_images
        self.primary, self.secondary = primary, secondary
        self.name = f"{primary.name}->{secondary.name}"
        self.last_used: str = primary.name
        self.cooldown = cooldown
        self._skip_primary_until = 0.0

    def _primary_available(self) -> bool:
        return time.monotonic() >= self._skip_primary_until

    def _primary_failed(self, e: Exception) -> None:
        self._skip_primary_until = time.monotonic() + self.cooldown
        log.warning(
            "%s failed (%s: %s); using %s, retrying %s in %.0fs",
            self.primary.name, type(e).__name__, str(e)[:160], self.secondary.name, self.primary.name, self.cooldown,
        )

    def generate(self, prompt, images=None, json_mode=False, system=None, max_tokens=1024, temperature=0.2) -> str:
        if self._primary_available():
            try:
                out = self.primary.generate(prompt, images, json_mode, system, max_tokens, temperature)
                self.last_used = self.primary.name
                return out
            except Exception as e:  # noqa: BLE001 - any primary failure should fall back
                self._primary_failed(e)
        self.last_used = self.secondary.name
        return self.secondary.generate(prompt, images, json_mode, system, max_tokens, temperature)

    def stream(self, prompt, images=None, system=None, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        if self._primary_available():
            it = self.primary.stream(prompt, images, system, max_tokens, temperature)
            try:
                first = next(it)
            except StopIteration:
                self.last_used = self.primary.name
                return
            except Exception as e:  # noqa: BLE001
                self._primary_failed(e)
            else:
                self.last_used = self.primary.name
                yield first
                yield from it
                return
        self.last_used = self.secondary.name
        yield from self.secondary.stream(prompt, images, system, max_tokens, temperature)
