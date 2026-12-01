"""Optional local backend: Ollama with a vision model (e.g. `ollama pull qwen2.5vl:7b`)."""
from __future__ import annotations

import base64
from collections.abc import Iterator

from src.llm.base import VisionLLM
from src.utils.images import resize_max_side, to_jpeg_bytes
from src.utils.timing import timed


class OllamaVisionLLM(VisionLLM):
    name = "ollama"

    def __init__(self, model: str, host: str | None = None, max_images: int = 3, image_max_side: int = 1024):
        import ollama  # imported lazily so the package is only needed for this backend

        super().__init__(max_images, image_max_side)
        self.client = ollama.Client(host=host) if host else ollama.Client()
        self.model = model

    def _messages(self, prompt, images, system) -> list[dict]:
        imgs = [
            base64.b64encode(to_jpeg_bytes(resize_max_side(i, self.image_max_side))).decode() for i in self._cap(images)
        ]
        msgs = [{"role": "system", "content": system}] if system else []
        msgs.append({"role": "user", "content": prompt, "images": imgs})
        return msgs

    def generate(self, prompt, images=None, json_mode=False, system=None, max_tokens=1024, temperature=0.2) -> str:
        with timed(f"ollama generate ({len(self._cap(images))} img)"):
            resp = self.client.chat(
                model=self.model,
                messages=self._messages(prompt, images, system),
                format="json" if json_mode else None,
                options={"num_predict": max_tokens, "temperature": temperature},
            )
        return self.clean(resp["message"]["content"])

    def stream(self, prompt, images=None, system=None, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        for part in self.client.chat(
            model=self.model,
            messages=self._messages(prompt, images, system),
            stream=True,
            options={"num_predict": max_tokens, "temperature": temperature},
        ):
            if text := part["message"]["content"]:
                yield text
