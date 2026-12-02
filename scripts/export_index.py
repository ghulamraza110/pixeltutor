"""Zip the page index + page images, e.g. at the end of the Colab notebook.

Usage:  python scripts\\export_index.py                       # -> pixeltutor_index.zip
        python scripts\\export_index.py --out D:\\backup\\index.zip
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from config import get_settings
from src.ingest.transfer import export_zip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("pixeltutor_index.zip"))
    args = ap.parse_args()
    s = get_settings()
    if not (s.qdrant_dir.exists() and any(s.qdrant_dir.iterdir())):
        raise SystemExit(f"No index in {s.qdrant_dir}. Index some pages first.")
    out = export_zip(s.data_dir, args.out)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
