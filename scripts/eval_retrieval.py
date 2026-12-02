"""How often does retrieval find the right page? Prints Recall@1 and Recall@3.

data\\eval\\questions.csv has two columns:  question,expected_page_id
expected_page_id = a page_id, or "<file>:<page number>" (e.g. physics_ch2.pdf:5); several allowed with "|".

Usage:
  python scripts\\eval_retrieval.py --user demo                       # the sample set (physics sample)
  python scripts\\eval_retrieval.py --user ali --csv data\\eval\\my_questions.csv
  python scripts\\eval_retrieval.py --user ali --list-pages           # page ids to put in your CSV
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from config import get_settings
from src.services import make_embedder, make_index
from src.utils.eval_metrics import first_hit_rank, parse_expected, recall_at
from src.utils.timing import setup_logging

K = 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("data/eval/questions.csv"))
    ap.add_argument("--user", default="student", help="whose library to search")
    ap.add_argument("--list-pages", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true", help="show the top pages for every question")
    args = ap.parse_args()
    setup_logging()
    sys.stdout.reconfigure(encoding="utf-8")

    s = get_settings()
    index = make_index(s)
    if index.count(owner=args.user) == 0:
        raise SystemExit(f"'{args.user}' has no pages in '{index.collection}'. Index some first.")

    if args.list_pages:
        for p in sorted(index.iter_points({"owner": args.user}), key=lambda p: (p.payload["source_file"],
                                                                                 p.payload["page_num"])):
            print(f"{p.payload['page_id']}  {p.payload['source_file']}:{p.payload['page_num']}")
        return

    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("question") or "").strip()]
    if not rows:
        raise SystemExit(f"No questions in {args.csv} (columns: question,expected_page_id)")

    embedder = make_embedder(s)
    ranks: list[int | None] = []
    t0 = time.perf_counter()
    print(f"\n{len(rows)} question(s), model {s.resolved_embed_model()}, user '{args.user}'\n")
    for r in rows:
        hits = index.search(embedder.embed_query(r["question"]), K, {"owner": args.user})
        rank = first_hit_rank([p for p, _ in hits], parse_expected(r["expected_page_id"]))
        ranks.append(rank)
        mark = {1: "✓ @1", 2: "✓ @2", 3: "✓ @3"}.get(rank, "✗   ")
        print(f"  {mark}  {r['question'][:70]}")
        if args.verbose or rank is None:
            got = ", ".join(f"{p.source_file}:{p.page_num}" for p, _ in hits)
            print(f"         expected {r['expected_page_id']}  got {got}")

    per_q = (time.perf_counter() - t0) / len(rows)
    print(f"\nRecall@1: {recall_at(ranks, 1):.0%}   Recall@3: {recall_at(ranks, 3):.0%}   "
          f"({len(rows)} questions, {per_q:.2f}s per query)")


if __name__ == "__main__":
    main()
