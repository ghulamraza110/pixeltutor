from __future__ import annotations

import logging

from config import Settings, get_settings
from src.llm.base import VisionLLM

log = logging.getLogger(__name__)


def _build(backend: str, s: Settings, retries: int) -> VisionLLM:
    if backend == "glm":
        from src.llm.glm_llm import GLMVisionLLM

        return GLMVisionLLM(
            s.glm_api_key, s.glm_model, s.glm_base_url, s.llm_max_images, s.image_max_side, retries=retries
        )
    if backend == "groq":
        from src.llm.groq_llm import GroqVisionLLM

        return GroqVisionLLM(
            s.groq_api_key, s.groq_model, s.llm_max_images, s.image_max_side,
            retries=retries, max_output_tokens=s.groq_max_output_tokens,
        )
    if backend == "ollama":
        from src.llm.ollama_llm import OllamaVisionLLM

        return OllamaVisionLLM(s.ollama_model, max_images=s.llm_max_images, image_max_side=s.image_max_side)
    raise ValueError(f"Unknown backend {backend!r} (use glm, groq or ollama)")


def get_llm(settings: Settings | None = None) -> VisionLLM:
    """LLM_BACKEND is tried first; LLM_FALLBACK (if set) takes over when it fails or has no API key."""
    s = settings or get_settings()
    fallback = s.llm_fallback if s.llm_fallback and s.llm_fallback != s.llm_backend else ""
    try:
        # With a fallback available, give up on the primary quickly instead of waiting out long backoffs.
        primary = _build(s.llm_backend, s, retries=1 if fallback else 5)
    except ValueError as e:
        if not fallback:
            raise
        log.warning("%s unavailable (%s). Using %s only.", s.llm_backend, e, fallback)
        return _build(fallback, s, retries=5)
    if not fallback:
        return primary
    try:
        # Short retries here too: FallbackLLM itself cycles primary/secondary with proper waits.
        secondary = _build(fallback, s, retries=2)
    except ValueError as e:
        log.warning("Fallback %s unavailable (%s). Using %s only.", fallback, e, s.llm_backend)
        return primary

    from src.llm.fallback import FallbackLLM

    return FallbackLLM(primary, secondary)
