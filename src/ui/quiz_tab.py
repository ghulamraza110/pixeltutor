"""Quiz tab (MCQs with instant feedback) + the shared quiz-session helpers used by the Flashcards tab."""
from __future__ import annotations

import uuid

import streamlit as st

from src.agents.quiz import MCQ, Flashcard
from src.graph.workflow import initial_state
from src.ingest.loader import PageRecord
from src.ui.common import Ctx, ensure_embedder, get_deps, get_graph, pages_for, show_page

SOURCES = ["A file", "A topic", "My weak topics", "Due reviews", "A chapter"]


def start_session(tab: str, items: list, pages: list[PageRecord], owner: str) -> None:
    """Store a fresh set of items for the Quiz or Flashcards tab."""
    known = {p.page_id: p for p in pages}
    missing = [i.source_page_id for i in items if i.source_page_id not in known]
    known.update(pages_for(missing, owner))
    st.session_state[f"session_{tab}"] = {
        "id": uuid.uuid4().hex[:8], "items": items, "pages": known, "answers": {}, "pos": 0, "flipped": False,
    }


def source_picker(ctx: Ctx, tab: str, kind: str) -> None:
    """Controls to build a new MCQ / flashcard set, via the LangGraph workflow."""
    deps = get_deps()
    c1, c2, c3 = st.columns([2, 2, 1])
    source = c1.radio("Study", SOURCES, horizontal=True, key=f"src_{tab}")
    topic = None
    filters = ctx.filters
    if source in ("A file", "A chapter"):
        key = "source_file" if source == "A file" else "chapter"
        options = deps.index.facets(owner=ctx.user)[key]
        default = options.index(filters[key]) if filters.get(key) in options else 0
        choice = c2.selectbox(source[2:].title(), options, index=default, key=f"{key}_{tab}") if options else None
        if not options:
            c2.info("No files yet. Upload some notes first." if source == "A file"
                    else "No chapters yet. Add a chapter name when uploading.")
        filters = {**filters, key: choice}
    elif source == "A topic":
        topic = c2.text_input("Topic", placeholder="e.g. acceleration", key=f"topic_{tab}").strip() or None
    elif source == "My weak topics":
        weak = deps.progress.get_weak_topics(ctx.user, n=3)
        c2.markdown("**Weak topics:** " + (", ".join(weak) if weak else "none yet. Take a quiz first."))
    n = c3.number_input("Items", 1, 10, 5, key=f"n_{tab}")
    fresh = st.checkbox("New questions (don't reuse a cached set)", key=f"fresh_{tab}")

    if not st.button(f"Start {tab.lower()}", type="primary", key=f"go_{tab}"):
        return

    model = MCQ if kind == "mcq" else Flashcard
    if source == "Due reviews":
        due = [d.item for d in deps.progress.get_due_reviews(ctx.user, limit=int(n) * 3)]
        items = [i for i in due if isinstance(i, model)][: int(n)]
        if not items:
            st.info("Nothing due for review right now. 🎉")
            return
        start_session(tab, items, [], ctx.user)
        return

    if source == "A file" and not filters.get("source_file"):
        st.warning("Pick a file first.")
        return
    if source == "A chapter" and not filters.get("chapter"):
        st.warning("Pick a chapter first.")
        return
    if source == "A topic" and not topic:
        st.warning("Type a topic first.")
        return
    if source == "A chapter":
        topic = filters["chapter"]  # quiz on the chapter's key concepts (retrieval is filtered to it too)
    about = topic or filters.get("source_file") if source != "My weak topics" else "weak topics"

    ensure_embedder()
    with st.spinner("Writing questions from your pages… (free-tier limits may add a short wait)"):
        out = get_graph().invoke(initial_state(
            ctx.user, f"{kind} on {about}", filters,
            intent="quiz", topic=topic, n=int(n), quiz_kind=kind, fresh=fresh,
            use_weak_topics=source == "My weak topics",
        ))
    if out.get("error"):
        st.error(out["error"])
        return
    quiz = out["quiz"]
    start_session(tab, quiz.items, [rp.page for rp in out.get("retrieved_pages") or []], ctx.user)
    if quiz.from_cache:
        st.toast("Loaded a saved set for these pages (tick 'New questions' for fresh ones).")


def source_link(page: PageRecord | None, key: str) -> None:
    if page is None:
        return
    if st.button(f"📄 {page.label()}", key=key, type="tertiary"):
        show_page(page.image_path, page.label())


def render(ctx: Ctx) -> None:
    st.subheader("Quiz")
    source_picker(ctx, "Quiz", "mcq")
    sess = st.session_state.get("session_Quiz")
    if not sess:
        return
    st.divider()
    deps = get_deps()
    answers: dict[int, bool] = sess["answers"]
    for i, q in enumerate(sess["items"]):
        with st.container(border=True):
            st.markdown(f"**Q{i + 1}. {q.question}**")
            st.caption(f"Topic: {q.topic}")
            done = i in answers
            choice = st.radio("Options", range(4), format_func=lambda j, q=q: f"{'ABCD'[j]}) {q.options[j]}",
                              index=None, key=f"q_{sess['id']}_{i}", disabled=done, label_visibility="collapsed")
            if not done:
                if st.button("Check", key=f"chk_{sess['id']}_{i}", disabled=choice is None):
                    ok = choice == q.correct_index
                    answers[i] = ok
                    deps.progress.record_attempt(ctx.user, q, correct=ok)
                    st.rerun()
            else:
                right = f"{'ABCD'[q.correct_index]}) {q.options[q.correct_index]}"
                (st.success if answers[i] else st.error)(
                    ("Correct! " if answers[i] else f"Not quite. Answer: {right}. ") + q.explanation)
                source_link(sess["pages"].get(q.source_page_id), key=f"src_{sess['id']}_{i}")

    if len(answers) == len(sess["items"]):
        score = sum(answers.values())
        weak = deps.progress.get_weak_topics(ctx.user, n=3)
        st.metric("Score", f"{score} / {len(answers)}")
        st.markdown("**Weak topics now:** " + (", ".join(weak) if weak else "none 🎉") + ". See the Dashboard tab.")
