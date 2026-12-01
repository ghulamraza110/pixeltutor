"""Index every image/PDF in a folder.

Usage:  python scripts\\index_folder.py data\\samples --subject Physics --chapter "2 Kinematics"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from config import get_settings
from src.ingest.loader import iter_folder, load_file
from src.services import make_embedder, make_index
from src.utils.timing import setup_logging, timed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--subject", default="")
    ap.add_argument("--chapter", default="")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()
    setup_logging()

    s = get_settings()
    files = iter_folder(args.folder)
    if not files:
        raise SystemExit(f"No images/PDFs found in {args.folder}")

    pages = []
    for f in files:
        pages += load_file(f.read_bytes(), f.name, s.uploads_dir, args.subject, args.chapter)
    print(f"{len(pages)} page(s) from {len(files)} file(s). Model: {s.resolved_embed_model()}")

    index = make_index(s)
    # Only load the (slow) model if something actually needs embedding.
    from src.ingest.indexer import point_id

    if len(index.existing_ids([point_id(p.image_hash) for p in pages])) == len({p.image_hash for p in pages}):
        print(f"All pages already indexed. Collection '{index.collection}' has {index.count()} page(s).")
        return

    embedder = make_embedder(s)
    with timed("indexing total"):
        done, skipped = index.index_pages(
            pages,
            embedder,
            batch_size=args.batch_size or s.embed_batch_size,
            progress=lambda d, t: print(f"  embedded {d}/{t}", flush=True),
        )
    print(f"Indexed {done}, skipped {skipped} (already indexed). Collection '{index.collection}' has {index.count()} page(s).")


if __name__ == "__main__":
    main()
