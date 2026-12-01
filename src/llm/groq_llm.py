"""Groq vision backend (free tier) with retry + exponential backoff on 429 / transient errors."""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from functools import partial

import groq
from PIL import Image

from src.llm.base import VisionLLM
from src.llm.retry import with_backoff as _with_backoff
from src.utils.images import to_data_url
from src.utils.timing import timed

log = logging.getLogger(__name__)

_RETRYABLE = (groq.RateLimitError, groq.APIConnectionError, groq.APITimeoutError, groq.InternalServerError)


class GroqVisionLLM(VisionLLM):
    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str,
        max_images: int = 3,
        image_max_side: int = 1024,
        retries: int = 5,
        max_output_tokens: int = 1000,
    ):
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Get a free key at https://console.groq.com/keys and put it in .env")
        super().__init__(max_images, image_max_side)
        # SDK retries are off: we handle backoff ourselves so it is logged and honors Retry-After.
        self.client = groq.Groq(api_key=api_key, max_retries=0)
        self.model = model
        self.max_output_tokens = max_output_tokens
        self._backoff = partial(_with_backoff, retryable=_RETRYABLE, label="Groq", retries=retries)

    def _messages(self, prompt: str, images: list[Image.Image] | None, system: str | None) -> list[dict]:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for img in self._cap(images):
            content.append({"type": "image_url", "image_url": {"url": to_data_url(img, self.image_max_side)}})
        msgs: list[dict] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": content})
        return msgs

    def generate(self, prompt, images=None, json_mode=False, system=None, max_tokens=1024, temperature=0.2) -> str:
        kwargs = dict(
            model=self.model,
            messages=self._messages(prompt, images, system),
            max_completion_tokens=min(max_tokens, self.max_output_tokens),
            temperature=temperature,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        with timed(f"groq generate ({len(self._cap(images))} img)"):
            resp = self._backoff(lambda: self.client.chat.completions.create(**kwargs))
        return self.clean(resp.choices[0].message.content)

    def stream(self, prompt, images=None, system=None, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        msgs = self._messages(prompt, images, system)
        start = time.perf_counter()
        # Retry only covers opening the stream; a mid-stream failure surfaces to the caller.
        chunks = self._backoff(
            lambda: self.client.chat.completions.create(
                model=self.model,
                messages=msgs,
                max_completion_tokens=min(max_tokens, self.max_output_tokens),
                temperature=temperature,
                stream=True,
            )
        )
        first = True
        for chunk in chunks:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if first:
                    log.info("groq first token after %.2fs", time.perf_counter() - start)
                    first = False
                yield delta
        log.info("groq stream took %.2fs", time.perf_counter() - start)
