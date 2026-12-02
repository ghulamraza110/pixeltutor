"""Terminal helpers shared by the CLI scripts: asking quiz items and printing progress."""
from __future__ import annotations

from src.agents.quiz import MCQ


def ask_item(i: int, item, page_label: str, show: bool = False) -> bool | None:
    """Ask one MCQ/flashcard. Returns correct?/knew-it?, or None in show mode."""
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
        print(f"   {'Correct!' if ok else 'Wrong. Answer: ' + 'ABCD'[item.correct_index]}  {item.explanation} (see {page_label})")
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
    return ans == "y"


def run_items(items, labels: dict[str, str], progress, user_id: str, show: bool = False) -> None:
    """Ask every item, record answers with the Progress agent, print score + weak topics."""
    score = 0
    for i, item in enumerate(items, 1):
        ok = ask_item(i, item, labels.get(item.source_page_id, f"page {item.source_page_id}"), show)
        if ok is None:
            continue
        score += ok
        card = progress.record_attempt(user_id, item, correct=ok)
        print(f"   (next review in {card.interval} day(s))\n")
    if not show:
        print(f"Score: {score}/{len(items)}")
        weak = progress.get_weak_topics(user_id, n=3)
        print("Weak topics now:", ", ".join(weak) if weak else "none")


def bar(x: float, width: int = 20) -> str:
    filled = round(x * width)
    return "#" * filled + "." * (width - filled)


def print_report(rep) -> None:
    if not rep.total_attempts:
        print(f"No quiz attempts yet for '{rep.user_id}'. Try: quiz me on <topic>")
        return
    print(f"User: {rep.user_id}   attempts: {rep.total_attempts}   accuracy: {rep.accuracy:.0%}   reviews due now: {rep.due_now}\n")
    print(f"{'topic':32s} {'mastery':>7s}  {'':20s}  right/total")
    for t in rep.topics:
        flag = "  <- weak" if t.topic in rep.weak_topics else ""
        print(f"{t.topic[:32]:32s} {t.mastery:7.0%}  {bar(t.mastery)}  {t.correct}/{t.attempts}{flag}")
    print("\nWeak topics:", ", ".join(rep.weak_topics) if rep.weak_topics else "none")
