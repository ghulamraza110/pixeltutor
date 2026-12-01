"""Timing helper so embedding / search / LLM latency shows up in logs."""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator

log = logging.getLogger("pixeltutor.timing")


@contextmanager
def timed(label: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        log.info("%s took %.2fs", label, time.perf_counter() - start)


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    # Silence noisy third-party loggers
    for name in ("httpx", "httpx2", "httpcore", "urllib3", "PIL", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.WARNING)
