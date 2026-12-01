"""Backend-agnostic interface for vision LLMs (Groq, Ollama, ...)."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator

from PIL import Image

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may have ```json fences or chatter around it.
    Returns the original text if no braces are found (the caller's JSON parse will then fail and retry)."""
    t = _FENCE_RE.sub("", text.strip())
    start, end = t.find("{"), t.rfind("}")
    return t[start : end + 1] if 0 <= start < end else t


class VisionLLM(ABC):
    """generate() returns the full text; stream() yields text chunks.

    Implementations must cap images at `max_images` (callers pass them best-first)
    and resize them to `image_max_side` before sending.
    """

    name: str = "base"

    def __init__(self, max_images: int = 3, image_max_side: int = 1024):
        self.max_images = max_images
        self.image_max_side = image_max_side

    @abstractmethod
    def generate(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
        json_mode: bool = False,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> str: ...

    @abstractmethod
    def stream(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> Iterator[str]: ...

    def _cap(self, images: list[Image.Image] | None) -> list[Image.Image]:
        return list(images or [])[: self.max_images]

    @staticmethod
    def clean(text: str) -> str:
        """Strip <think> blocks some reasoning models emit."""
        return _THINK_RE.sub("", text or "").strip()
