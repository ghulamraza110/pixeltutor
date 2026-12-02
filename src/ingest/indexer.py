"""Store page embeddings in embedded Qdrant (multivector, MaxSim) and search them.

Every page belongs to one user (`owner` in the payload). Searches are filtered by owner, so each
student only ever sees their own notes; the same photo uploaded by two users is two separate points.
"""
from __future__ import annotations

import logging
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from src.embeddings.colpali import ColPaliEmbedder
from src.ingest.loader import PageRecord
from src.utils.timing import timed

log = logging.getLogger(__name__)

_NS = uuid.UUID("6f1c2d8e-4b5a-4c3e-9a7f-1d2e3f4a5b6c")

# Payload fields a search may be narrowed by.
FILTER_KEYS = ("owner", "subject", "chapter", "source_file")


def point_id(owner: str, image_hash: str) -> str:
    """Deterministic Qdrant id per (owner, page) -> re-indexing the same page is a no-op.
    An empty owner gives the id used before pages had owners."""
    return str(uuid.uuid5(_NS, f"{owner}:{image_hash}" if owner else image_hash))


def make_filter(filters: Mapping[str, str | None] | None) -> qm.Filter | None:
    """{'owner': 'ali', 'chapter': None} -> Qdrant filter on the non-empty keys."""
    filters = {k: v for k, v in (filters or {}).items() if v}
    if unknown := set(filters) - set(FILTER_KEYS):
        raise ValueError(f"Unknown filter key(s): {sorted(unknown)}")
    conds = [qm.FieldCondition(key=k, match=qm.MatchValue(value=v)) for k, v in filters.items()]
    return qm.Filter(must=conds) if conds else None


class PageIndex:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    @classmethod
    def open(cls, path: Path, collection: str) -> PageIndex:
        path.mkdir(parents=True, exist_ok=True)
        return cls(QdrantClient(path=str(path)), collection)

    def _exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self, dim: int) -> None:
        if self._exists():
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
        if not ids or not self._exists():
            return set()
        found = self.client.retrieve(self.collection, ids=ids, with_payload=False, with_vectors=False)
        return {str(p.id) for p in found}

    def missing(self, pages: list[PageRecord]) -> list[PageRecord]:
        """Pages (deduped) that still need embedding."""
        unique = {point_id(p.owner, p.image_hash): p for p in pages}
        existing = self.existing_ids(list(unique))
        return [p for pid, p in unique.items() if pid not in existing]

    def index_pages(
        self,
        pages: list[PageRecord],
        embedder: ColPaliEmbedder | None,
        batch_size: int = 4,
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[int, int]:
        """Embed + upsert pages not yet indexed. Returns (indexed, skipped)."""
        todo = self.missing(pages)
        skipped = len(pages) - len(todo)
        if not todo:
            return 0, skipped
        if embedder is None:
            raise ValueError("an embedder is needed: some pages are not indexed yet")

        done = 0
        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            vecs = embedder.embed_images([p.open_image() for p in chunk], batch_size=batch_size)
            self.ensure_collection(int(vecs[0].shape[-1]))
            with timed(f"upsert {len(chunk)} point(s)"):
                self.client.upsert(
                    self.collection,
                    points=[
                        qm.PointStruct(id=point_id(p.owner, p.image_hash), vector=v.tolist(), payload=p.model_dump())
                        for p, v in zip(chunk, vecs)
                    ],
                )
            done += len(chunk)
            if progress:
                progress(done, len(todo))
        return done, skipped

    def search(
        self, query_vec: np.ndarray, top_k: int = 3, filters: Mapping[str, str | None] | None = None
    ) -> list[tuple[PageRecord, float]]:
        if not self._exists():
            return []
        with timed("qdrant search"):
            res = self.client.query_points(
                self.collection, query=query_vec.tolist(), query_filter=make_filter(filters),
                limit=top_k, with_payload=True,
            )
        return [(PageRecord(**p.payload), float(p.score)) for p in res.points]

    # ---- browsing -----------------------------------------------------------------------
    def iter_points(self, filters: Mapping[str, str | None] | None = None, fields: list[str] | bool = True,
                with_vectors: bool = False) -> Iterator[qm.Record]:
        offset = None
        while self._exists():
            pts, offset = self.client.scroll(self.collection, scroll_filter=make_filter(filters), limit=256,
                                             offset=offset, with_payload=fields, with_vectors=with_vectors)
            yield from pts
            if offset is None:
                break

    def get_pages(self, page_ids: list[str], owner: str | None = None) -> dict[str, PageRecord]:
        """page_id -> PageRecord, for labelling citations of stored quiz cards."""
        if not page_ids or not self._exists():
            return {}
        conds = [qm.FieldCondition(key="page_id", match=qm.MatchAny(any=list(page_ids)))]
        if owner:
            conds.append(qm.FieldCondition(key="owner", match=qm.MatchValue(value=owner)))
        pts, _ = self.client.scroll(self.collection, scroll_filter=qm.Filter(must=conds),
                                    limit=len(page_ids) * 4, with_payload=True)
        return {p.payload["page_id"]: PageRecord(**p.payload) for p in pts}

    def count(self, owner: str | None = None) -> int:
        if not self._exists():
            return 0
        return self.client.count(self.collection, count_filter=make_filter({"owner": owner}), exact=True).count

    def facets(self, owner: str | None = None) -> dict[str, list[str]]:
        """Distinct subjects / chapters / files (of one owner), for UI dropdowns."""
        seen: dict[str, set[str]] = {k: set() for k in ("subject", "chapter", "source_file")}
        for p in self.iter_points({"owner": owner}, fields=list(seen)):
            for k, vals in seen.items():
                vals.add(p.payload.get(k, ""))
        return {k: sorted(v for v in vals if v) for k, vals in seen.items()}

    def documents(self, owner: str) -> list[dict]:
        """One row per uploaded file of this owner: source_file, pages, subject, chapter."""
        rows: dict[str, dict] = {}
        pages: Counter[str] = Counter()
        for p in self.iter_points({"owner": owner}, fields=["source_file", "subject", "chapter"]):
            name = p.payload["source_file"]
            pages[name] += 1
            rows.setdefault(name, {"source_file": name, "subject": p.payload.get("subject", ""),
                                   "chapter": p.payload.get("chapter", "")})
        return [{**rows[n], "pages": pages[n]} for n in sorted(rows, key=str.lower)]

    def delete_document(self, owner: str, source_file: str) -> int:
        """Remove one user's file from the index (and its page images if nobody else uses them)."""
        if not owner or not source_file:
            raise ValueError("owner and source_file are required")
        flt = {"owner": owner, "source_file": source_file}
        pts = list(self.iter_points(flt, fields=["image_path"]))
        if not pts:
            return 0
        self.client.delete(self.collection, points_selector=qm.PointIdsList(points=[p.id for p in pts]))
        for path in {p.payload["image_path"] for p in pts}:
            still_used, _ = self.client.scroll(
                self.collection, limit=1, with_payload=False,
                scroll_filter=qm.Filter(must=[qm.FieldCondition(key="image_path", match=qm.MatchValue(value=path))]),
            )
            if not still_used:
                Path(path).unlink(missing_ok=True)
        log.info("Deleted %d page(s) of %s for %s", len(pts), source_file, owner)
        return len(pts)

    def assign_owner(self, owner: str) -> int:
        """Give pages indexed before owners existed to `owner` (one-time migration). Returns pages moved."""
        old = [p for p in self.iter_points(with_vectors=True) if not p.payload.get("owner")]
        if not old:
            return 0
        moved = []
        for p in old:
            payload = {**p.payload, "owner": owner}
            moved.append(qm.PointStruct(id=point_id(owner, payload["image_hash"]), vector=p.vector, payload=payload))
        for i in range(0, len(moved), 64):
            self.client.upsert(self.collection, points=moved[i : i + 64])
        self.client.delete(self.collection, points_selector=qm.PointIdsList(points=[p.id for p in old]))
        return len(old)
