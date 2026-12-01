"""Test retrieval from the CLI.

Usage:  python scripts\\query.py "what is acceleration" [--top-k 3] [--subject Physics] [--chapter ...]
"""
from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from config import get_settings
from src.services import make_embedder, make_index
from src.utils.timing import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--subject")
    ap.add_argument("--chapter")
    args = ap.parse_args()
    setup_logging()

    s = get_settings()
    index = make_index(s)
    if index.count() == 0:
        raise SystemExit(f"Collection '{index.collection}' is empty. Run scripts\\index_folder.py first.")

    qvec = make_embedder(s).embed_query(args.question)
    hits = index.search(qvec, top_k=args.top_k or s.top_k, subject=args.subject, chapter=args.chapter)
    print(f"\nTop {len(hits)} page(s) for: {args.question!r}")
    for rank, (page, score) in enumerate(hits, 1):
        print(f"  {rank}. score={score:7.3f}  {page.label():35s}  id={page.page_id}  {page.image_path}")


if __name__ == "__main__":
    main()
