"""Primary LLM with automatic fallback (e.g. Groq first, GLM if Groq fails)."""
from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Callable, Iterator
from typing import TypeVar

from src.llm.base import VisionLLM
from src.llm.retry import retry_after

log = logging.getLogger(__name__)
T = TypeVar("T")


def _is_transient(e: Exception) -> bool:
    """Rate limits / overload / network: worth waiting for. Bad key or bad request: not."""
    status = getattr(e, "status_code", None)
    if status in (408, 429, 500, 502, 503, 504):
        return True
    name = type(e).__name__
    return "Connection" in name or "Timeout" in name


class FallbackLLM(VisionLLM):
    """Tries `primary`, then `secondary`. If both fail with transient errors, waits and repeats
    (up to `rounds` times), so free-tier per-minute limits cause a pause instead of a crash.

    After a primary failure the primary is skipped for `cooldown` seconds in the first round
    (a simple circuit breaker), so an overloaded service doesn't add its delay to every request.

    Streaming: falls back only if a backend fails before its first chunk, so the user never sees
    a half answer from one model followed by a full answer from the other.
    """

    def __init__(
        self,
        primary: VisionLLM,
        secondary: VisionLLM,
        cooldown: float = 120.0,
        rounds: int = 3,
        max_wait: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        # Use the stricter image cap so the Tutor's citations stay valid whichever model answers.
        super().__init__(min(primary.max_images, secondary.max_images), primary.image_max_side)
        primary.max_images = secondary.max_images = self.max_images
        self.primary, self.secondary = primary, secondary
        self.name = f"{primary.name}->{secondary.name}"
        self.last_used: str = primary.name
        self.cooldown, self.rounds, self.max_wait, self._sleep = cooldown, rounds, max_wait, sleep
        self._skip_primary_until = 0.0

    def _run(self, call: Callable[[VisionLLM], T]) -> T:
        last: Exception | None = None
        for rnd in range(self.rounds):
            cooling = rnd == 0 and time.monotonic() < self._skip_primary_until
            order = [self.secondary] if cooling else [self.primary, self.secondary]
            errors: list[Exception] = []
            for llm in order:
                try:
                    out = call(llm)
                    self.last_used = llm.name
                    return out
                except Exception as e:  # noqa: BLE001 - any backend failure should fall through
                    errors.append(e)
                    last = e
                    log.warning("%s failed (%s: %s)", llm.name, type(e).__name__, str(e)[:160])
                    if llm is self.primary:
                        self._skip_primary_until = time.monotonic() + self.cooldown
            if rnd == self.rounds - 1 or not any(_is_transient(e) for e in errors):
                break
            waits = [w for e in errors if (w := retry_after(e))]
            wait = min(self.max_wait, min(waits) if waits else 10.0 * (rnd + 1))
            log.warning("All LLM backends busy; waiting %.0fs (round %d/%d)", wait, rnd + 1, self.rounds)
            self._sleep(wait)
        assert last is not None
        raise last

    def generate(self, prompt, images=None, json_mode=False, system=None, max_tokens=1024, temperature=0.2) -> str:
        return self._run(lambda llm: llm.generate(prompt, images, json_mode, system, max_tokens, temperature))

    def stream(self, prompt, images=None, system=None, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        def open_stream(llm: VisionLLM) -> Iterator[str]:
            it = llm.stream(prompt, images, system, max_tokens, temperature)
            first = next(it, None)  # errors before the first chunk trigger fallback
            return it if first is None else itertools.chain([first], it)

        yield from self._run(open_stream)
