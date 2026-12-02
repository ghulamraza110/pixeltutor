"""Generate a quiz from your indexed pages, take it in the terminal, and save your progress.

Usage:
  python scripts\\quiz.py --topic "acceleration"                 # 5 MCQs, interactive, saved
  python scripts\\quiz.py --chapter "2 Kinematics" --n 3
  python scripts\\quiz.py --topic "vectors" --type flashcard
  python scripts\\quiz.py --weak                                 # quiz on YOUR weak topics
  python scripts\\quiz.py --revise                               # SM-2 reviews due today (no LLM call)
  python scripts\\quiz.py --topic "velocity" --show                # just print questions + answers
  python scripts\\quiz.py --topic "velocity" --fresh               # ignore the cache, generate new
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from config import get_settings
from src.agents.quiz import MCQ, QuizAgent
from src.services import make_progress
from src.utils.timing import setup_logging


def ask_item(i: int, item, page_label: str, show: bool) -> bool | None:
    """Ask one MCQ/flashcard. Returns correct?/knew-it?, or None in --show mode."""
    if isinstance(item, MCQ):
        print(f"Q{i}. {item.question}   [{item.topic}]")
        for j, opt in enumerate(item.options):
            print(f"   {'ABCD'[j]}) {opt}")
        if show:
            print(f"   Answer: {'ABCD'[item.correct_index]}. {item.explanation} (see {page_label})\n")
            return None
        ans = ""
        while ans not in ("A", "B", "C", "D"):
            ans = input("   Your answer (A-D): ").strip().upper()[:1]
        ok = "ABCD".index(ans) == item.correct_index
        print(f"   {'Correct!' if ok else 'Wrong. Answer: ' + 'ABCD'[item.correct_index]}  {item.explanation} (see {page_label})\n")
        return ok
    print(f"Card {i}. {item.front}   [{item.topic}]")
    if not show:
        input("   (press Enter to flip)")
    print(f"   -> {item.back} (see {page_label})")
    if show:
        print()
        return None
    ans = ""
    while ans not in ("y", "n"):
        ans = input("   Did you know it? (y/n): ").strip().lower()[:1]
    print()
    return ans == "y"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", help="what the quiz should be about")
    ap.add_argument("--subject")
    ap.add_argument("--chapter")
    ap.add_argument("--weak", action="store_true", help="quiz on your weakest topics")
    ap.add_argument("--revise", action="store_true", help="re-ask questions due for SM-2 review")
    ap.add_argument("--user", default="student")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--type", choices=["mcq", "flashcard"], default="mcq")
    ap.add_argument("--show", action="store_true", help="print questions with answers, no interaction, not saved")
    ap.add_argument("--fresh", action="store_true", help="skip the quiz cache")
    args = ap.parse_args()
    if not (args.topic or args.chapter or args.weak or args.revise):
        ap.error("give --topic, --chapter, --weak or --revise")
    setup_logging()
    sys.stdout.reconfigure(encoding="utf-8")

    s = get_settings()
    progress = make_progress(s)

    # Page labels for citations ("see Page 3 of notes.pdf"), filled per mode below.
    labels: dict[str, str] = {}

    if args.revise:
        due = progress.get_due_reviews(args.user, limit=args.n)
        if not due:
            print("Nothing due for review. Come back later, or take a new quiz.")
            return
        items = [d.item for d in due]
        print(f"{len(items)} review(s) due (stored questions, no LLM call)\n")
    else:
        from src.agents.retriever import RetrieverAgent
        from src.llm import get_llm
        from src.services import make_embedder, make_index
        from src.utils.quiz_cache import QuizCache

        focus = args.topic
        if args.weak:
            weak = progress.get_weak_topics(args.user, n=3)
            if not weak:
                print("No weak topics yet. Take a few quizzes first (or everything is above 60% mastery).")
                return
            print("Your weak topics:", ", ".join(weak))
            focus = ", ".join(weak)

        llm = get_llm(s)
        retriever = RetrieverAgent(make_embedder(s), make_index(s), top_k=llm.max_images)
        query = focus or f"key concepts and definitions in {args.chapter}"
        pages = retriever.retrieve(query, args.subject, args.chapter)
        labels = {rp.page.page_id: rp.page.label() for rp in pages}
        print("Using pages:", ", ".join(labels.values()))

        quiz = QuizAgent(llm, QuizCache(s.data_dir / "cache" / "quizzes")).generate(
            pages, args.n, args.type, focus=focus, use_cache=not args.fresh,
            known_topics=progress.known_topics(args.user),
        )
        items = quiz.items
        src = "cache" if quiz.from_cache else getattr(llm, "last_used", llm.name)
        print(f"\n{len(items)} {args.type}(s) (from {src})\n")

    score = 0
    for i, item in enumerate(items, 1):
        label = labels.get(item.source_page_id, f"page {item.source_page_id}")
        ok = ask_item(i, item, label, args.show)
        if ok is None:
            continue
        score += ok
        card = progress.record_attempt(args.user, item, correct=ok)
        print(f"   (next review in {card.interval} day(s))\n")

    if not args.show:
        print(f"Score: {score}/{len(items)}")
        weak = progress.get_weak_topics(args.user, n=3)
        print("Weak topics now:", ", ".join(weak) if weak else "none")


if __name__ == "__main__":
    main()
