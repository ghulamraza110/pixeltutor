"""Merge an index built elsewhere (e.g. pixeltutor_index.zip from the Colab notebook) into data\\.

Existing pages are kept; only new ones are added. Stop the Streamlit app first.

Usage:  python scripts\\import_index.py Downloads\\pixeltutor_index.zip
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from config import CPU_EMBED_MODEL, GPU_EMBED_MODEL, collection_for, get_settings
from src.ingest.transfer import import_zip
from src.utils.timing import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", type=Path)
    args = ap.parse_args()
    setup_logging()
    s = get_settings()

    results = import_zip(args.zip, s.data_dir)
    for r in results:
        print(f"{r.collection}: added {r.added} page(s), {r.skipped} were already here")

    local = s.collection_name()
    imported = {r.collection for r in results}
    if imported and local not in imported:
        print(f"\nNote: this laptop searches '{local}', but the import is in {', '.join(sorted(imported))}.")
        for model in (CPU_EMBED_MODEL, GPU_EMBED_MODEL):
            if collection_for(model) in imported:
                print(f"Add EMBED_MODEL={model} to .env to use it (each model has its own index).")


if __name__ == "__main__":
    main()
