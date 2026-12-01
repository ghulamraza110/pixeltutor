"""Tutor agent: explains step by step using ONLY the retrieved page images, with page citations."""
from __future__ import annotations

import re
from collections.abc import Iterator

from pydantic import BaseModel

from src.agents.retriever import RetrievedPage
from src.llm.base import VisionLLM

NOT_FOUND = "I couldn't find the answer to this in your uploaded pages."

SYSTEM = f"""You are a patient study tutor. You can see photos/scans of the student's own notes and textbook pages.

Rules:
- Answer ONLY from what is visible on the provided pages. Do not use outside knowledge to fill gaps.
- If the pages do not contain the answer, reply with exactly: "{NOT_FOUND}" and then one short sentence
  saying what the pages DO cover.
- Explain step by step in simple language, like to a high-school student. Use short paragraphs or numbered steps.
- Cite pages with their tag, e.g. [P1] or [P2], right after the sentence that uses them.
- Copy formulas exactly as they appear on the page."""

_TAG_RE = re.compile(r"\[P(\d+)\]")


class TutorAnswer(BaseModel):
    answer: str
    cited_page_ids: list[str]
    found: bool


def build_prompt(question: str, pages: list[RetrievedPage]) -> str:
    lines = ["The images below are, in order:"]
    for i, rp in enumerate(pages, 1):
        p = rp.page
        meta = ", ".join(x for x in (p.subject, p.chapter) if x)
        lines.append(f"[P{i}] = {p.label()}" + (f" ({meta})" if meta else ""))
    lines += ["", f"Student's question: {question}"]
    return "\n".join(lines)


class CitationRewriter:
    """Turns [P1] tags into '(see Page 3 of notes.pdf)' and records cited page ids.

    Works on streamed chunks: a tag split across chunks (e.g. '[P' + '1]') is held back until complete.
    """

    def __init__(self, pages: list[RetrievedPage]):
        self.pages = pages
        self.cited: list[str] = []
        self._buf = ""

    def _sub(self, m: re.Match) -> str:
        idx = int(m.group(1)) - 1
        if not 0 <= idx < len(self.pages):
            return ""  # model invented a tag -> drop it
        page = self.pages[idx].page
        if page.page_id not in self.cited:
            self.cited.append(page.page_id)
        return f"(see {page.label()})"

    def feed(self, chunk: str) -> str:
        self._buf += chunk
        # Hold back a trailing fragment that could still become a tag: '[', '[P', '[P12'.
        m = re.search(r"\[(P\d*)?$", self._buf)
        cut = m.start() if m else len(self._buf)
        ready, self._buf = self._buf[:cut], self._buf[cut:]
        return _TAG_RE.sub(self._sub, ready)

    def flush(self) -> str:
        out, self._buf = _TAG_RE.sub(self._sub, self._buf), ""
        return out


class TutorAgent:
    def __init__(self, llm: VisionLLM):
        self.llm = llm

    def _visible(self, pages: list[RetrievedPage]) -> list[RetrievedPage]:
        # Only pages the LLM can actually see (backend image cap) are offered as citable.
        return pages[: self.llm.max_images]

    def answer(self, question: str, pages: list[RetrievedPage]) -> TutorAnswer:
        chunks, box = self.stream_with_result(question, pages)
        for _ in chunks:
            pass
        assert box.result is not None
        return box.result

    def stream(
        self, question: str, pages: list[RetrievedPage], _rewriter_out: list | None = None
    ) -> Iterator[str]:
        """Yield the answer text as it is generated (citations already rewritten).
        Use `stream_with_result()` if you also need the cited page ids."""
        visible = self._visible(pages)
        if not visible:
            yield NOT_FOUND + " No pages are indexed yet, or none matched your filters."
            return
        rw = CitationRewriter(visible)
        if _rewriter_out is not None:
            _rewriter_out.append(rw)
        for chunk in self.llm.stream(
            build_prompt(question, visible), [rp.page.open_image() for rp in visible], system=SYSTEM
        ):
            if out := rw.feed(chunk):
                yield out
        if tail := rw.flush():
            yield tail

    def stream_with_result(self, question: str, pages: list[RetrievedPage]) -> tuple[Iterator[str], "_ResultBox"]:
        """For UIs: returns (chunk iterator, box). After the iterator is exhausted, box.result is set."""
        box = _ResultBox()

        def gen() -> Iterator[str]:
            holder: list = []
            parts = []
            for c in self.stream(question, pages, holder):
                parts.append(c)
                yield c
            box.result = self._result("".join(parts), holder[0] if holder else None)

        return gen(), box

    @staticmethod
    def _result(text: str, rewriter: CitationRewriter | None) -> TutorAnswer:
        found = NOT_FOUND not in text
        cited = rewriter.cited if (rewriter and found) else []
        return TutorAnswer(answer=text.strip(), cited_page_ids=cited, found=found)


class _ResultBox:
    result: TutorAnswer | None = None
