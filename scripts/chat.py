"""Chat with pixeltutor in the terminal. Every message goes through the LangGraph workflow:
the router decides explain / quiz / revise / progress and runs the right agents.

Usage:
  python scripts\\chat.py                          # interactive
  python scripts\\chat.py --user ali --chapter "2 Kinematics"
  python scripts\\chat.py -m "explain displacement"   # one message, then exit

Try:  explain acceleration | quiz me on vectors | 3 flashcards about speed | revise | how am I doing?
"""
from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401
from _cli import print_report, run_items

from src.graph.workflow import Deps, build_graph, initial_state
from src.utils.timing import setup_logging, timed


def handle(graph, deps: Deps, args, text: str) -> None:
    final: dict = {}
    streamed = False
    with timed("graph run"):
        filters = {"source_file": args.file, "subject": args.subject, "chapter": args.chapter}
        for mode, chunk in graph.stream(initial_state(args.user, text, filters),
                                        stream_mode=["custom", "values"]):
            if mode == "custom":
                if not streamed:
                    print("\nTutor: ", end="")
                    streamed = True
                print(chunk["token"], end="", flush=True)
            else:
                final = chunk

    intent = final.get("intent")
    print(f"\n[intent: {intent} via {final.get('routed_by')}]")
    if final.get("error"):
        print("Sorry:", final["error"])
        return

    pages = final.get("retrieved_pages") or []
    labels = {rp.page.page_id: rp.page.label() for rp in pages}
    if intent == "explain":
        ans = final["answer"]
        cited = [labels.get(pid, pid) for pid in ans.cited_page_ids]
        print("Pages:", ", ".join(cited) if cited else "none cited")
    elif intent in ("quiz", "revise") and final.get("quiz"):
        quiz = final["quiz"]
        if final.get("weak_topics") and not final.get("topic"):
            print("Focusing on your weak topics:", ", ".join(final["weak_topics"]))
        print(f"{len(quiz.items)} item(s){' (cached)' if quiz.from_cache else ''}\n")
        run_items(quiz.items, labels, deps.progress, args.user)
    elif intent == "revise":
        due = final.get("due_reviews") or []
        print(f"{len(due)} review(s) due (stored questions, no LLM call)\n")
        run_items([d.item for d in due], {}, deps.progress, args.user)
    elif intent == "progress":
        print()
        print_report(final["report"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="student")
    ap.add_argument("--file", help="only use this uploaded file, e.g. notes.pdf")
    ap.add_argument("--subject")
    ap.add_argument("--chapter")
    ap.add_argument("-m", "--message", help="send one message and exit")
    args = ap.parse_args()
    setup_logging()
    sys.stdout.reconfigure(encoding="utf-8")

    deps = Deps()
    graph = build_graph(deps)
    if args.message:
        handle(graph, deps, args, args.message)
        return

    print("pixeltutor chat. Try: 'explain acceleration', 'quiz me on vectors', 'revise', 'how am I doing?'. 'exit' to quit.")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("exit", "quit", "q"):
            break
        if text:
            handle(graph, deps, args, text)


if __name__ == "__main__":
    main()
