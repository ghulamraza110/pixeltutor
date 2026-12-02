"""Shared factory for the heavy singletons (embedder, index). Streamlit wraps these in cache_resource."""
from __future__ import annotations

from config import Settings, get_settings
from src.embeddings.colpali import ColPaliEmbedder, get_embedder
from src.ingest.indexer import PageIndex


def make_embedder(settings: Settings | None = None) -> ColPaliEmbedder:
    s = settings or get_settings()
    return get_embedder(s.resolved_embed_model(), s.resolved_longest_edge())


def make_index(settings: Settings | None = None) -> PageIndex:
    s = settings or get_settings()
    return PageIndex.open(s.qdrant_dir, s.collection_name())


def make_progress(settings: Settings | None = None):
    from src.agents.progress import ProgressAgent
    from src.db.models import make_engine

    s = settings or get_settings()
    return ProgressAgent(make_engine(s.db_path))
