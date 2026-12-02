"""Move an index between machines (e.g. built on Colab GPU, used on a Windows laptop).

export_zip: data/qdrant + data/uploads -> one .zip
import_zip: merge that .zip into the local data dir. Points already present are skipped, nothing local
is overwritten, and page image paths are rewritten to the local uploads folder.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from src.ingest.indexer import PageIndex

log = logging.getLogger(__name__)

PARTS = ("qdrant", "uploads")


def export_zip(data_dir: Path, out: Path) -> Path:
    """Zip the index and page images. Run it when no other process has the index open."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for part in PARTS:
            for f in sorted((data_dir / part).rglob("*")):
                if f.is_file() and f.name != ".lock":
                    z.write(f, f.relative_to(data_dir).as_posix())
    return out


def _file_name(path: str) -> str:
    """Basename of a path written on Linux (Colab) or Windows."""
    return (PureWindowsPath(path) if "\\" in path else PurePosixPath(path)).name


def _safe_extract(z: zipfile.ZipFile, dest: Path) -> None:
    root = dest.resolve()
    for m in z.infolist():
        target = (dest / m.filename).resolve()
        if not target.is_relative_to(root) or PurePosixPath(m.filename).parts[0] not in PARTS:
            raise ValueError(f"Unexpected file in export: {m.filename}")
    z.extractall(dest)


@dataclass
class ImportResult:
    collection: str
    added: int
    skipped: int


def import_zip(zip_path: Path, data_dir: Path) -> list[ImportResult]:
    uploads = data_dir / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    (data_dir / "qdrant").mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(zip_path) as z:
            _safe_extract(z, tmp_dir)
        src_client = QdrantClient(path=str(tmp_dir / "qdrant"))
        dst_client = QdrantClient(path=str(data_dir / "qdrant"))
        try:
            for c in src_client.get_collections().collections:
                results.append(_merge(PageIndex(src_client, c.name), PageIndex(dst_client, c.name),
                                      tmp_dir / "uploads", uploads))
        finally:
            src_client.close()  # release the files so the temp folder can be deleted (Windows)
            dst_client.close()
    return results


def _merge(src: PageIndex, dst: PageIndex, src_uploads: Path, dst_uploads: Path) -> ImportResult:
    points = list(src.iter_points(with_vectors=True))
    if not points:
        return ImportResult(src.collection, 0, 0)
    dst.ensure_collection(len(points[0].vector[0]))
    existing = dst.existing_ids([str(p.id) for p in points])
    new = []
    for p in points:
        if str(p.id) in existing:
            continue
        name = _file_name(p.payload["image_path"])
        target = dst_uploads / name
        if not target.exists() and (src_uploads / name).exists():
            shutil.copy2(src_uploads / name, target)
        new.append(qm.PointStruct(id=p.id, vector=p.vector, payload={**p.payload, "image_path": str(target)}))
    for i in range(0, len(new), 64):
        dst.client.upsert(dst.collection, points=new[i : i + 64])
    log.info("Imported %d page(s) into %s (%d already there)", len(new), dst.collection, len(existing))
    return ImportResult(src.collection, len(new), len(existing))
