"""Flashcards tab: flip cards one at a time; 'knew it / didn't' feeds SM-2."""
from __future__ import annotations

import streamlit as st

from src.ui.common import Ctx, get_deps
from src.ui.quiz_tab import source_link, source_picker


def render(ctx: Ctx) -> None:
    st.subheader("Flashcards")
    source_picker(ctx, "Flashcards", "flashcard")
    sess = st.session_state.get("session_Flashcards")
    if not sess:
        return
    st.divider()
    items, pos = sess["items"], sess["pos"]

    if pos >= len(items):
        knew = sum(sess["answers"].values())
        st.success(f"Done! You knew {knew} of {len(items)} cards. They'll come back when SM-2 says they're due.")
        return

    card = items[pos]
    st.progress(pos / len(items), text=f"Card {pos + 1} of {len(items)}")
    with st.container(border=True):
        st.caption(f"Topic: {card.topic}")
        st.markdown(f"### {card.front}")
        if sess["flipped"]:
            st.divider()
            st.markdown(card.back)
            source_link(sess["pages"].get(card.source_page_id), key=f"fc_src_{sess['id']}_{pos}")

    if not sess["flipped"]:
        if st.button("Flip", type="primary", key=f"flip_{sess['id']}_{pos}"):
            sess["flipped"] = True
            st.rerun()
        return

    c1, c2, _ = st.columns([1, 1, 3])
    for col, label, knew in ((c1, "✅ Knew it", True), (c2, "❌ Didn't", False)):
        if col.button(label, key=f"{knew}_{sess['id']}_{pos}", width="stretch"):
            card_state = get_deps().progress.record_attempt(ctx.user, card, correct=knew)
            sess["answers"][pos] = knew
            sess["pos"] += 1
            sess["flipped"] = False
            st.toast(f"Next review in {card_state.interval} day(s)")
            st.rerun()
