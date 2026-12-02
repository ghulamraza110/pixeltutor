"""Test retrieval (and optionally the Tutor answer) from the CLI.

Usage:
  python scripts\\query.py "what is acceleration"
  python scripts\\query.py "what is acceleration" --answer
  python scripts\\query.py "explain velocity" --answer --weak "displacement,vectors"
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from config import get_settings
from src.agents.retriever import RetrieverAgent
from src.services import make_embedder, make_index
from src.utils.timing import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--user", default="student", help="search this user's library")
    ap.add_argument("--file", help="only this uploaded file, e.g. notes.pdf")
    ap.add_argument("--subject")
    ap.add_argument("--chapter")
    ap.add_argument("--weak", help="comma-separated weak topics to boost")
    ap.add_argument("--answer", action="store_true", help="also ask the Tutor agent (uses Groq)")
    args = ap.parse_args()
    setup_logging()
    # Windows consoles default to cp1252; LLM answers often contain symbols like Δ or →.
    sys.stdout.reconfigure(encoding="utf-8")

    s = get_settings()
    index = make_index(s)
    if index.count(owner=args.user) == 0:
        raise SystemExit(f"'{args.user}' has no pages yet. Run scripts\\index_folder.py <folder> --user {args.user} first.")

    retriever = RetrieverAgent(make_embedder(s), index, top_k=args.top_k or s.top_k, max_pages=s.max_pages)
    weak = [w.strip() for w in args.weak.split(",")] if args.weak else None
    filters = {"owner": args.user, "source_file": args.file, "subject": args.subject, "chapter": args.chapter}
    pages = retriever.retrieve(args.question, filters, weak)

    print(f"\nTop {len(pages)} page(s) for: {args.question!r}")
    for rank, rp in enumerate(pages, 1):
        tag = "  (weak-topic boost)" if rp.via_weak_topic else ""
        print(f"  {rank}. score={rp.score:7.3f}  {rp.page.label():30s} id={rp.page.page_id}{tag}")

    if args.answer:
        from src.agents.tutor import TutorAgent
        from src.llm import get_llm

        llm = get_llm(s)
        tutor = TutorAgent(llm)
        print(f"\n--- Tutor ({llm.name}) ---")
        chunks, box = tutor.stream_with_result(args.question, pages)
        for chunk in chunks:
            print(chunk, end="", flush=True)
        print("\n")
        res = box.result
        print(f"found in notes: {res.found}   cited page ids: {res.cited_page_ids}   answered by: {getattr(llm, 'last_used', llm.name)}")


if __name__ == "__main__":
    main()
