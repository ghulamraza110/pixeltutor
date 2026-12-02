"""Retriever agent: question (+ filters, + weak topics) -> best-matching page images."""
from __future__ import annotations

import logging
from collections.abc import Mapping

from pydantic import BaseModel

from src.embeddings.colpali import ColPaliEmbedder
from src.ingest.indexer import PageIndex
from src.ingest.loader import PageRecord

log = logging.getLogger(__name__)


class RetrievedPage(BaseModel):
    page: PageRecord
    score: float
    via_weak_topic: bool = False  # found by the weak-topic boost search


def merge_hits(
    primary: list[tuple[PageRecord, float]], boosted: list[tuple[PageRecord, float]], max_pages: int
) -> list[RetrievedPage]:
    """Dedupe by page_id keeping the best score; primary hits win ties. Sorted best-first, capped."""
    best: dict[str, RetrievedPage] = {}
    for hits, is_boost in ((primary, False), (boosted, True)):
        for page, score in hits:
            cur = best.get(page.page_id)
            if cur is None or score > cur.score:
                best[page.page_id] = RetrievedPage(page=page, score=score, via_weak_topic=is_boost and cur is None)
    return sorted(best.values(), key=lambda r: r.score, reverse=True)[:max_pages]


class RetrieverAgent:
    def __init__(self, embedder: ColPaliEmbedder, index: PageIndex, top_k: int = 3, max_pages: int = 5):
        self.embedder = embedder
        self.index = index
        self.top_k = top_k
        self.max_pages = max_pages

    def retrieve(
        self,
        query: str,
        filters: Mapping[str, str | None] | None = None,
        weak_topics: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedPage]:
        """filters: owner / subject / chapter / source_file (see indexer.FILTER_KEYS)."""
        k = top_k or self.top_k
        primary = self.index.search(self.embedder.embed_query(query), k, filters)

        boosted: list[tuple[PageRecord, float]] = []
        if weak_topics:
            # Second search with the weak topics appended, so pages on topics the student
            # struggles with surface alongside the direct answer.
            biased = f"{query} (related: {', '.join(weak_topics)})"
            boosted = self.index.search(self.embedder.embed_query(biased), k, filters)

        pages = merge_hits(primary, boosted, self.max_pages if weak_topics else k)
        log.info("Retrieved %s", [(p.page.label(), round(p.score, 2)) for p in pages])
        return pages
