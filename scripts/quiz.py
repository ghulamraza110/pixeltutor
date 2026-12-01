"""Generate a quiz from your indexed pages and take it in the terminal.

Usage:
  python scripts\\quiz.py --topic "acceleration"                 # 5 MCQs, interactive
  python scripts\\quiz.py --chapter "2 Kinematics" --n 3
  python scripts\\quiz.py --topic "vectors" --type flashcard
  python scripts\\quiz.py --topic "velocity" --show                # just print questions + answers
  python scripts\\quiz.py --topic "velocity" --fresh               # ignore the cache, generate new
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from config import get_settings
from src.agents.quiz import MCQ, QuizAgent
from src.agents.retriever import RetrieverAgent
from src.llm import get_llm
from src.services import make_embedder, make_index
from src.utils.quiz_cache import QuizCache
from src.utils.timing import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", help="what the quiz should be about")
    ap.add_argument("--subject")
    ap.add_argument("--chapter")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--type", choices=["mcq", "flashcard"], default="mcq")
    ap.add_argument("--show", action="store_true", help="print questions with answers, no interaction")
    ap.add_argument("--fresh", action="store_true", help="skip the cache")
    args = ap.parse_args()
    if not (args.topic or args.chapter):
        ap.error("give --topic and/or --chapter")
    setup_logging()
    sys.stdout.reconfigure(encoding="utf-8")

    s = get_settings()
    llm = get_llm(s)
    retriever = RetrieverAgent(make_embedder(s), make_index(s), top_k=llm.max_images)
    query = args.topic or f"key concepts and definitions in {args.chapter}"
    pages = retriever.retrieve(query, args.subject, args.chapter)
    print("Using pages:", ", ".join(rp.page.label() for rp in pages))

    agent = QuizAgent(llm, QuizCache(s.data_dir / "cache" / "quizzes"))
    quiz = agent.generate(pages, args.n, args.type, focus=args.topic, use_cache=not args.fresh)
    by_id = {rp.page.page_id: rp.page for rp in pages}
    src = "cache" if quiz.from_cache else getattr(llm, "last_used", llm.name)
    print(f"\n{len(quiz.items)} {args.type}(s) (from {src})\n")

    score = 0
    for i, item in enumerate(quiz.items, 1):
        page = by_id[item.source_page_id].label()
        if isinstance(item, MCQ):
            print(f"Q{i}. {item.question}   [{item.topic}]")
            for j, opt in enumerate(item.options):
                print(f"   {'ABCD'[j]}) {opt}")
            if args.show:
                print(f"   Answer: {'ABCD'[item.correct_index]}. {item.explanation} (see {page})\n")
                continue
            ans = ""
            while ans not in ("A", "B", "C", "D"):
                ans = input("   Your answer (A-D): ").strip().upper()[:1]
            ok = "ABCD".index(ans) == item.correct_index
            score += ok
            print(f"   {'Correct!' if ok else 'Wrong. Answer: ' + 'ABCD'[item.correct_index]}  {item.explanation} (see {page})\n")
        else:
            print(f"Card {i}. {item.front}   [{item.topic}]")
            if not args.show:
                input("   (press Enter to flip)")
            print(f"   -> {item.back} (see {page})\n")

    if isinstance(quiz.items[0], MCQ) and not args.show:
        print(f"Score: {score}/{len(quiz.items)}")


if __name__ == "__main__":
    main()
