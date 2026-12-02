"""Retrieval evaluation helpers: which retrieved page counts as a hit, Recall@k.

An expected page is written either as its page_id (16 hex chars, see `eval_retrieval.py --list-pages`)
or as "<file>:<page number>", e.g. "physics_ch2.pdf:5". Several acceptable pages: separate with "|".
"""
from __future__ import annotations

from pathlib import Path

from src.ingest.loader import PageRecord


def parse_expected(cell: str) -> list[str]:
    return [e.strip() for e in cell.split("|") if e.strip()]


def is_hit(page: PageRecord, expected: str) -> bool:
    if expected == page.page_id:
        return True
    file, sep, num = expected.rpartition(":")
    return bool(sep) and num.strip().isdigit() and page.page_num == int(num) and \
        Path(page.source_file).name.lower() == file.strip().lower()


def first_hit_rank(pages: list[PageRecord], expected: list[str]) -> int | None:
    """1-based rank of the first relevant page, or None if none was retrieved."""
    for rank, page in enumerate(pages, 1):
        if any(is_hit(page, e) for e in expected):
            return rank
    return None


def recall_at(ranks: list[int | None], k: int) -> float:
    """Share of questions whose relevant page is in the top k."""
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0
