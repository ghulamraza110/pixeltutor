"""Download one chapter of OpenStax College Physics (CC BY 4.0) into data/samples for testing.

Usage:  python scripts\\download_samples.py [--chapter 2] [--max-pages 15]
"""
from __future__ import annotations

import argparse
import re

import _bootstrap  # noqa: F401
import pymupdf as fitz
import requests

from config import get_settings

BOOK_URL = "https://assets.openstax.org/oscms-prodcms/media/documents/College_Physics-WEB_2s5sHvR.pdf"
ATTRIBUTION = (
    "OpenStax, College Physics. OpenStax CNX. https://openstax.org/details/books/college-physics "
    "- licensed under CC BY 4.0"
)


def download(url: str, dest) -> None:
    if dest.exists():
        print(f"Using cached {dest}")
        return
    print(f"Downloading {url} (large file, one time only)...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        got, next_report = 0, 0.1
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if total and got / total >= next_report:
                    print(f"  {got / total:4.0%} of {total / 1e6:.0f} MB", flush=True)
                    next_report += 0.1
        tmp.rename(dest)


def chapter_range(doc: fitz.Document, chapter: int) -> tuple[int, int, str]:
    """Find chapter N in the PDF outline -> (first_page, last_page) 0-based inclusive."""
    toc = [(lvl, title, page) for lvl, title, page in doc.get_toc() if lvl == 1]
    pat = re.compile(rf"^\s*(Chapter\s+)?{chapter}\s+\S")
    for i, (_, title, page) in enumerate(toc):
        if pat.match(title):
            end = toc[i + 1][2] - 2 if i + 1 < len(toc) else doc.page_count - 1
            return page - 1, end, title
    raise SystemExit(f"Chapter {chapter} not found in PDF outline")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapter", type=int, default=2, help="chapter number (2 = Kinematics)")
    ap.add_argument("--max-pages", type=int, default=15, help="cap pages so CPU indexing stays quick")
    args = ap.parse_args()

    s = get_settings()
    cache = s.data_dir / "cache"
    samples = s.data_dir / "samples"
    cache.mkdir(parents=True, exist_ok=True)
    samples.mkdir(parents=True, exist_ok=True)

    book = cache / "college_physics.pdf"
    download(BOOK_URL, book)

    with fitz.open(book) as doc:
        start, end, title = chapter_range(doc, args.chapter)
        end = min(end, start + args.max_pages - 1)
        out = fitz.open()
        out.insert_pdf(doc, from_page=start, to_page=end)
        name = samples / f"physics_ch{args.chapter}.pdf"
        out.save(name)
        out.close()
    (samples / "ATTRIBUTION.txt").write_text(ATTRIBUTION + "\n", encoding="utf-8")
    print(f"Saved {end - start + 1} pages of '{title}' to {name}")


if __name__ == "__main__":
    main()
