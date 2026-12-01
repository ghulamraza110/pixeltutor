"""Store page embeddings in embedded Qdrant (multivector, MaxSim) and search them."""
from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from src.embeddings.colpali import ColPaliEmbedder
from src.ingest.loader import PageRecord
from src.utils.timing import timed

log = logging.getLogger(__name__)

_NS = uuid.UUID("6f1c2d8e-4b5a-4c3e-9a7f-1d2e3f4a5b6c")


def point_id(image_hash: str) -> str:
    """Deterministic Qdrant id from the image hash -> re-indexing the same page is a no-op."""
    return str(uuid.uuid5(_NS, image_hash))


class PageIndex:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    @classmethod
    def open(cls, path: Path, collection: str) -> PageIndex:
        path.mkdir(parents=True, exist_ok=True)
        return cls(QdrantClient(path=str(path)), collection)

    def ensure_collection(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config=qm.VectorParams(
                size=dim,
                distance=qm.Distance.COSINE,
                multivector_config=qm.MultiVectorConfig(comparator=qm.MultiVectorComparator.MAX_SIM),
                on_disk=True,
            ),
        )
        log.info("Created collection %s (dim=%d)", self.collection, dim)

    def existing_ids(self, ids: list[str]) -> set[str]:
        if not ids or not self.client.collection_exists(self.collection):
            return set()
        found = self.client.retrieve(self.collection, ids=ids, with_payload=False, with_vectors=False)
        return {str(p.id) for p in found}

    def index_pages(
        self,
        pages: list[PageRecord],
        embedder: ColPaliEmbedder,
        batch_size: int = 4,
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[int, int]:
        """Embed + upsert pages not yet indexed. Returns (indexed, skipped)."""
        # Dedupe within this call too (same page uploaded twice).
        unique = {p.image_hash: p for p in pages}
        existing = self.existing_ids([point_id(h) for h in unique])
        todo = [p for h, p in unique.items() if point_id(h) not in existing]
        skipped = len(pages) - len(todo)
        if not todo:
            return 0, skipped

        done = 0
        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            vecs = embedder.embed_images([p.open_image() for p in chunk], batch_size=batch_size)
            self.ensure_collection(int(vecs[0].shape[-1]))
            with timed(f"upsert {len(chunk)} point(s)"):
                self.client.upsert(
                    self.collection,
                    points=[
                        qm.PointStruct(id=point_id(p.image_hash), vector=v.tolist(), payload=p.model_dump())
                        for p, v in zip(chunk, vecs)
                    ],
                )
            done += len(chunk)
            if progress:
                progress(done, len(todo))
        return done, skipped

    def search(
        self, query_vec: np.ndarray, top_k: int = 3, subject: str | None = None, chapter: str | None = None
    ) -> list[tuple[PageRecord, float]]:
        if not self.client.collection_exists(self.collection):
            return []
        conds = [
            qm.FieldCondition(key=k, match=qm.MatchValue(value=v))
            for k, v in (("subject", subject), ("chapter", chapter))
            if v
        ]
        with timed("qdrant search"):
            res = self.client.query_points(
                self.collection,
                query=query_vec.tolist(),
                query_filter=qm.Filter(must=conds) if conds else None,
                limit=top_k,
                with_payload=True,
            )
        return [(PageRecord(**p.payload), float(p.score)) for p in res.points]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection).count

    def facets(self) -> dict[str, list[str]]:
        """Distinct subjects/chapters, for UI dropdowns."""
        subjects, chapters = set(), set()
        offset = None
        while self.client.collection_exists(self.collection):
            pts, offset = self.client.scroll(
                self.collection, limit=256, offset=offset, with_payload=["subject", "chapter"]
            )
            for p in pts:
                subjects.add(p.payload.get("subject", ""))
                chapters.add(p.payload.get("chapter", ""))
            if offset is None:
                break
        return {"subject": sorted(s for s in subjects if s), "chapter": sorted(c for c in chapters if c)}
