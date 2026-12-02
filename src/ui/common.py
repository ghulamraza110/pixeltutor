"""Shared Streamlit pieces: cached agents/graph, sidebar context, page thumbnails."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from src.graph.workflow import Deps, build_graph
from src.ingest.loader import PageRecord


@st.cache_resource(show_spinner=False)
def get_deps() -> Deps:
    """One set of agents per server process (models load once, Qdrant opened once)."""
    return Deps()


@st.cache_resource(show_spinner=False)
def get_graph():
    return build_graph(get_deps())


def ensure_embedder() -> None:
    """Load the embedding model with a visible spinner the first time it's needed."""
    deps = get_deps()
    if "embedder" not in deps.__dict__:
        with st.spinner("Loading the page-embedding model (first time can take ~1 minute)…"):
            _ = deps.embedder


ALL_NOTES = "All my notes"
ALL = "All"


@dataclass
class Ctx:
    user: str
    document: str | None = None  # one uploaded file, or None = the whole library
    subject: str | None = None
    chapter: str | None = None

    @property
    def filters(self) -> dict[str, str]:
        """Search scope inside this user's library (the graph adds the owner itself)."""
        f = {"source_file": self.document, "subject": self.subject, "chapter": self.chapter}
        return {k: v for k, v in f.items() if v}


def sidebar() -> Ctx:
    deps = get_deps()
    st.sidebar.title("pixeltutor")
    st.sidebar.caption("Study from your own notes, as images.")
    user = st.sidebar.text_input("Your name", value="student",
                                 help="Each name has its own notes library and progress.").strip() or "student"
    facets = deps.index.facets(owner=user)
    document = st.sidebar.selectbox("Search in", [ALL_NOTES, *facets["source_file"]],
                                    help="Answers and quizzes only use pages from here.")
    subject = chapter = ALL
    if facets["subject"] or facets["chapter"]:
        with st.sidebar.expander("More filters"):
            subject = st.selectbox("Subject", [ALL, *facets["subject"]])
            chapter = st.selectbox("Chapter", [ALL, *facets["chapter"]])
    st.sidebar.divider()
    s = deps.settings
    st.sidebar.caption(f"LLM: {s.llm_backend}" + (f" → {s.llm_fallback} fallback" if s.llm_fallback else ""))
    st.sidebar.caption(f"Your pages: {deps.index.count(owner=user)}")
    return Ctx(user, None if document == ALL_NOTES else document,
               None if subject == ALL else subject, None if chapter == ALL else chapter)


@st.dialog("Page", width="large")
def show_page(path: str, label: str) -> None:
    st.caption(label)
    st.image(path, width="stretch")


def thumbnails(pages: list[PageRecord], key: str, cited: set[str] | None = None, cols: int = 5) -> None:
    """Grid of small page images; the button under each opens it full size."""
    if not pages:
        return
    grid = st.columns(cols)
    for i, page in enumerate(pages):
        with grid[i % cols]:
            if Path(page.image_path).exists():
                st.image(page.image_path, width="stretch")
            mark = "📌 " if cited and page.page_id in cited else ""
            if st.button(f"{mark}{page.label()}", key=f"{key}_{i}_{page.page_id}", type="tertiary"):
                show_page(page.image_path, page.label())


def pages_for(page_ids: list[str], owner: str) -> dict[str, PageRecord]:
    return get_deps().index.get_pages(list(dict.fromkeys(page_ids)), owner=owner)
