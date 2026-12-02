"""One-time: give pages indexed before per-user libraries existed to a user, and optionally
move one file to another user (e.g. the physics sample book to 'demo').

Close the Streamlit app first (embedded Qdrant allows one process at a time).

Usage:
  python scripts\\migrate_owner.py --list                       # who owns which files
  python scripts\\migrate_owner.py --user student               # old pages -> student
  python scripts\\migrate_owner.py --move physics_ch2.pdf --from student --to demo
"""
from __future__ import annotations

import argparse
from collections import Counter

import _bootstrap  # noqa: F401

from config import get_settings
from src.ingest.loader import PageRecord
from src.services import make_index
from src.utils.timing import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--user", help="owner for pages that have none")
    ap.add_argument("--move", metavar="FILE", help="file name to move between users")
    ap.add_argument("--from", dest="src")
    ap.add_argument("--to", dest="dst")
    args = ap.parse_args()
    setup_logging()
    index = make_index(get_settings())

    if args.user:
        print(f"Gave {index.assign_owner(args.user)} page(s) without an owner to '{args.user}'.")
    if args.move:
        if not (args.src and args.dst):
            ap.error("--move needs --from and --to")
        print(f"Moved {move_file(index, args.move, args.src, args.dst)} page(s) of {args.move} "
              f"from '{args.src}' to '{args.dst}'.")
    if args.list or not (args.user or args.move):
        rows = Counter((p.payload.get("owner") or "(none)", p.payload["source_file"])
                       for p in index.iter_points(fields=["owner", "source_file"]))
        for (owner, f), n in sorted(rows.items()):
            print(f"  {owner:12s} {f:40s} {n} page(s)")
        if not rows:
            print("  (no pages indexed)")


def move_file(index, source_file: str, src: str, dst: str) -> int:
    """Re-own a file's points: copy with the new owner (same vectors), then delete the old ones."""
    from qdrant_client import models as qm

    from src.ingest.indexer import point_id

    old = list(index.iter_points({"owner": src, "source_file": source_file}, with_vectors=True))
    if not old:
        return 0
    new = [qm.PointStruct(id=point_id(dst, p.payload["image_hash"]), vector=p.vector,
                          payload=PageRecord(**{**p.payload, "owner": dst}).model_dump()) for p in old]
    index.client.upsert(index.collection, points=new)
    index.client.delete(index.collection, points_selector=qm.PointIdsList(points=[p.id for p in old]))
    return len(old)


if __name__ == "__main__":
    main()
