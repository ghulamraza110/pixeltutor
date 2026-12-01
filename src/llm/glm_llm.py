"""Z.ai GLM vision backend (GLM-4.6V-Flash is free) via its OpenAI-compatible endpoint.

Differences from Groq handled here:
- Vision models don't support `response_format`, so JSON mode is done by prompt + extracting the JSON object.
- "thinking" is on by default (slow); we ask for it disabled and only use `content`, never `reasoning_content`.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from functools import partial

import openai

from src.llm.base import VisionLLM, extract_json
from src.llm.retry import with_backoff
from src.utils.images import to_data_url
from src.utils.timing import timed

log = logging.getLogger(__name__)

_RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)
JSON_INSTRUCTION = "\n\nRespond with ONLY one valid JSON object. No markdown fences, no text before or after it."


class GLMVisionLLM(VisionLLM):
    name = "glm"

    def __init__(
        self,
        api_key: str,
        model: str = "glm-4.6v-flash",
        base_url: str = "https://api.z.ai/api/paas/v4",
        max_images: int = 3,
        image_max_side: int = 1024,
        retries: int = 5,
        thinking: bool = False,
    ):
        if not api_key:
            raise ValueError("GLM_API_KEY is missing. Get a free key at https://z.ai (API Keys) and put it in .env")
        super().__init__(max_images, image_max_side)
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=120)
        self.model = model
        self.extra_body = {"thinking": {"type": "enabled" if thinking else "disabled"}}
        self._backoff = partial(with_backoff, retryable=_RETRYABLE, label="GLM", retries=retries)

    def _messages(self, prompt: str, images, system: str | None) -> list[dict]:
        content: list[dict] = [
            {"type": "image_url", "image_url": {"url": to_data_url(img, self.image_max_side)}} for img in self._cap(images)
        ]
        content.append({"type": "text", "text": prompt})
        msgs: list[dict] = [{"role": "system", "content": system}] if system else []
        msgs.append({"role": "user", "content": content})
        return msgs

    def _create(self, **kwargs):
        try:
            return self._backoff(lambda: self.client.chat.completions.create(extra_body=self.extra_body, **kwargs))
        except openai.BadRequestError as e:
            # Some GLM models reject the `thinking` switch; retry once without it.
            if "thinking" not in str(e).lower() or not self.extra_body:
                raise
            log.info("GLM model rejected 'thinking' param, retrying without it")
            self.extra_body = {}
            return self._backoff(lambda: self.client.chat.completions.create(**kwargs))

    def generate(self, prompt, images=None, json_mode=False, system=None, max_tokens=1024, temperature=0.2) -> str:
        if json_mode:
            prompt += JSON_INSTRUCTION
        with timed(f"glm generate ({len(self._cap(images))} img)"):
            resp = self._create(
                model=self.model,
                messages=self._messages(prompt, images, system),
                max_tokens=max_tokens,
                temperature=temperature,
            )
        text = self.clean(resp.choices[0].message.content or "")
        return extract_json(text) if json_mode else text

    def stream(self, prompt, images=None, system=None, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        start = time.perf_counter()
        chunks = self._create(
            model=self.model,
            messages=self._messages(prompt, images, system),
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        first = True
        for chunk in chunks:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if first:
                    log.info("glm first token after %.2fs", time.perf_counter() - start)
                    first = False
                yield delta
        log.info("glm stream took %.2fs", time.perf_counter() - start)
