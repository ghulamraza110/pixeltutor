"""Upload tab: photos/PDFs -> page images -> embeddings in Qdrant, in the current user's own library."""
from __future__ import annotations

import streamlit as st

from src.ingest.loader import load_file
from src.ui.common import Ctx, ensure_embedder, get_deps, thumbnails
from src.utils.timing import timed


def render(ctx: Ctx) -> None:
    st.subheader("Upload notes")
    st.caption("Any subject: photos of handwritten notes, whiteboards or book pages (JPG/PNG), or PDFs. "
               "Pages are indexed as images (no OCR), so diagrams and handwriting count. "
               f"They go into **{ctx.user}**'s library only.")
    _upload_form(ctx)
    st.divider()
    _library(ctx)


def _upload_form(ctx: Ctx) -> None:
    deps = get_deps()
    s = deps.settings
    files = st.file_uploader("Files", type=["jpg", "jpeg", "png", "webp", "pdf"], accept_multiple_files=True,
                             label_visibility="collapsed")
    c1, c2 = st.columns(2)
    subject = c1.text_input("Subject (optional)", placeholder="e.g. Biology")
    chapter = c2.text_input("Chapter (optional)", placeholder="e.g. Cell structure")

    if not st.button("Index pages", type="primary", disabled=not files):
        return

    bar = st.progress(0.0, text="Reading files…")
    pages = []
    for i, f in enumerate(files, 1):
        try:
            pages += load_file(f.getvalue(), f.name, s.uploads_dir, subject.strip(), chapter.strip(), owner=ctx.user)
        except Exception as e:  # noqa: BLE001 - one bad file shouldn't stop the rest
            st.warning(f"Skipped {f.name}: {e}")
        bar.progress(i / len(files) * 0.1, text=f"Read {i}/{len(files)} file(s)")
    if not pages:
        bar.empty()
        st.error("No pages could be read from these files.")
        return

    if deps.index.missing(pages):
        ensure_embedder()
    with timed("ui indexing"):
        done, skipped = deps.index.index_pages(
            pages, deps.__dict__.get("embedder"), batch_size=s.embed_batch_size,
            progress=lambda d, t: bar.progress(0.1 + 0.9 * d / t, text=f"Embedding page {d}/{t}…"),
        )
    bar.progress(1.0, text="Done")
    st.success(f"Indexed {done} new page(s), skipped {skipped} already in your library. "
               f"Your pages: {deps.index.count(owner=ctx.user)}.")
    thumbnails(pages, key="upload")


def _library(ctx: Ctx) -> None:
    deps = get_deps()
    docs = deps.index.documents(ctx.user)
    st.markdown(f"#### Your notes ({len(docs)} file{'s' if len(docs) != 1 else ''})")
    if not docs:
        st.caption("Nothing here yet. Upload a few pages above.")
        return
    st.caption("Pick one under 'Search in' in the sidebar to ask or quiz on just that file.")
    for i, d in enumerate(docs):
        name, meta = st.columns([6, 1], vertical_alignment="center")
        extra = " · ".join(x for x in (d["subject"], d["chapter"]) if x)
        name.markdown(f"📄 **{d['source_file']}**  \n{d['pages']} page(s)" + (f" · {extra}" if extra else ""))
        with meta.popover("🗑️", help="Remove this file from your library"):
            st.write(f"Remove **{d['source_file']}** and its {d['pages']} page(s)? Your quiz history stays.")
            if st.button("Remove", type="primary", key=f"del_{i}_{d['source_file']}"):
                n = deps.index.delete_document(ctx.user, d["source_file"])
                st.toast(f"Removed {n} page(s) of {d['source_file']}")
                st.rerun()
