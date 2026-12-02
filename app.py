"""pixeltutor web app.  Run:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from src.ui import ask, dashboard, flashcards, quiz_tab, upload
from src.ui.common import sidebar
from src.utils.timing import setup_logging

st.set_page_config(page_title="pixeltutor", page_icon="📚", layout="wide")
setup_logging()

ctx = sidebar()
tabs = st.tabs(["📤 Upload", "💬 Ask", "📝 Quiz", "🃏 Flashcards", "📊 Dashboard"])
for tab, module in zip(tabs, (upload, ask, quiz_tab, flashcards, dashboard)):
    with tab:
        module.render(ctx)
