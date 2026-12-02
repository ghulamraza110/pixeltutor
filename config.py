"""Application settings loaded from .env (never hardcode secrets)."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent

GPU_EMBED_MODEL = "vidore/colqwen2-v1.0"
CPU_EMBED_MODEL = "vidore/colSmol-256M"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    llm_backend: str = "groq"  # glm | groq | ollama  (tried first)
    llm_fallback: str = "glm"  # used when the primary fails or has no key; empty = no fallback

    glm_api_key: str = ""
    glm_model: str = "glm-4.6v-flash"
    glm_base_url: str = "https://api.z.ai/api/paas/v4"

    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    # Free tier: 1000 output tokens/minute; a request asking for more is rejected outright.
    groq_max_output_tokens: int = 1000
    ollama_model: str = "qwen2.5vl:7b"
    llm_max_images: int = 3

    embed_model: str = ""  # empty -> auto by CUDA availability
    embed_batch_size: int = 4
    # Page resolution for ColSmol: -1 = auto (1024 on CPU, model default on GPU), 0 = model default.
    embed_longest_edge: int = -1
    top_k: int = 3
    max_pages: int = 5
    image_max_side: int = 1024

    data_dir: Path = ROOT / "data"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def qdrant_dir(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "progress.db"

    def resolved_embed_model(self) -> str:
        if self.embed_model:
            return self.embed_model
        import torch  # imported lazily: config must stay cheap to import

        return GPU_EMBED_MODEL if torch.cuda.is_available() else CPU_EMBED_MODEL

    def resolved_longest_edge(self) -> int:
        if self.embed_longest_edge >= 0:
            return self.embed_longest_edge
        import torch

        return 0 if torch.cuda.is_available() else 1024

    def collection_name(self) -> str:
        return collection_for(self.resolved_embed_model())


def collection_for(model_name: str) -> str:
    """One collection per embedding model: different models' vectors are not comparable."""
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.split("/")[-1].lower()).strip("_")
    return f"pages__{slug}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
