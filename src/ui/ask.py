"""Ask tab: chat with the Tutor; answers stream in, cited pages shown as thumbnails."""
from __future__ import annotations

import streamlit as st

from src.graph.workflow import initial_state
from src.ui.common import Ctx, ensure_embedder, get_graph, thumbnails


def _render_message(msg: dict, idx: int) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("pages"):
            cited = set(msg.get("cited") or [])
            ordered = sorted(msg["pages"], key=lambda p: p.page_id not in cited)  # cited first
            st.caption("📌 = cited in the answer. Click a page to enlarge.")
            thumbnails(ordered, key=f"msg{idx}", cited=cited)


def render(ctx: Ctx) -> None:
    st.subheader("Ask about your notes")
    if ctx.document:
        st.caption(f"Searching only in **{ctx.document}**. Change it under 'Search in' in the sidebar.")
    history: list[dict] = st.session_state.setdefault(f"chat_{ctx.user}", [])
    for i, msg in enumerate(history):
        _render_message(msg, i)

    prompt = st.chat_input("Ask a question, e.g. 'explain displacement' (or 'quiz me on vectors')", key="ask_input")
    if not prompt:
        return
    history.append({"role": "user", "content": prompt})
    _render_message(history[-1], len(history) - 1)
    ensure_embedder()

    final: dict = {}

    def tokens():
        for mode, chunk in get_graph().stream(initial_state(ctx.user, prompt, ctx.filters),
                                              stream_mode=["custom", "values"]):
            if mode == "custom":
                yield chunk["token"]
            else:
                final.update(chunk)

    with st.chat_message("assistant"):
        with st.spinner("Searching your notes…"):
            streamed = st.write_stream(tokens())
        msg = {"role": "assistant", "content": streamed or ""}
        intent = final.get("intent")
        if final.get("error"):
            msg["content"] = f"⚠️ {final['error']}"
        elif intent == "explain" and final.get("answer"):
            msg["content"] = final["answer"].answer
            msg["pages"] = [rp.page for rp in final.get("retrieved_pages") or []]
            msg["cited"] = final["answer"].cited_page_ids
        elif intent in ("quiz", "revise"):
            msg["content"] = _hand_off_quiz(final)
        elif intent == "progress" and final.get("report"):
            r = final["report"]
            weak = ", ".join(r.weak_topics) or "none"
            msg["content"] = (f"You've answered **{r.total_attempts}** questions ({r.accuracy:.0%} correct). "
                              f"Weak topics: **{weak}**. Reviews due now: **{r.due_now}**. See the Dashboard tab.")
    history.append(msg)
    st.rerun()


def _hand_off_quiz(final: dict) -> str:
    """Quiz requests typed in the chat are prepared here and taken in the Quiz/Flashcards tab."""
    from src.ui.quiz_tab import start_session

    user = final["user_id"]
    if final.get("quiz"):
        quiz = final["quiz"]
        tab = "Flashcards" if quiz.kind == "flashcard" else "Quiz"
        start_session(tab, quiz.items, [rp.page for rp in final.get("retrieved_pages") or []], user)
        return f"Your {len(quiz.items)}-item {quiz.kind} set is ready. Open the **{tab}** tab. ✅"
    if final.get("due_reviews"):
        items = [d.item for d in final["due_reviews"]]
        mcqs = [i for i in items if i.__class__.__name__ == "MCQ"]
        cards = [i for i in items if i.__class__.__name__ == "Flashcard"]
        if mcqs:
            start_session("Quiz", mcqs, [], user)
        if cards:
            start_session("Flashcards", cards, [], user)
        return f"{len(items)} review(s) are due: {len(mcqs)} in the **Quiz** tab, {len(cards)} in **Flashcards**."
    return "Nothing to quiz on yet."
