"""Show your progress: per-topic mastery, weak topics, reviews due.

Usage:  python scripts\\progress.py [--user student]
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from src.services import make_progress


def bar(x: float, width: int = 20) -> str:
    filled = round(x * width)
    return "#" * filled + "." * (width - filled)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="student")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    rep = make_progress().report(args.user)
    if not rep.total_attempts:
        print(f"No quiz attempts yet for '{args.user}'. Try: python scripts\\quiz.py --topic \"acceleration\"")
        return

    print(f"User: {rep.user_id}   attempts: {rep.total_attempts}   accuracy: {rep.accuracy:.0%}   reviews due now: {rep.due_now}\n")
    print(f"{'topic':32s} {'mastery':>7s}  {'':20s}  right/total")
    for t in rep.topics:
        flag = "  <- weak" if t.topic in rep.weak_topics else ""
        print(f"{t.topic[:32]:32s} {t.mastery:7.0%}  {bar(t.mastery)}  {t.correct}/{t.attempts}{flag}")
    print("\nWeak topics:", ", ".join(rep.weak_topics) if rep.weak_topics else "none")


if __name__ == "__main__":
    main()
