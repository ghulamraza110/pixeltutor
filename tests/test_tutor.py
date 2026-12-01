from collections.abc import Iterator

from PIL import Image

from src.agents.retriever import RetrievedPage, merge_hits
from src.agents.tutor import NOT_FOUND, CitationRewriter, TutorAgent
from src.ingest.loader import PageRecord
from src.llm.base import VisionLLM


def _page(pid: str, num: int, tmp_path=None) -> PageRecord:
    path = ""
    if tmp_path is not None:
        path = str(tmp_path / f"{pid}.jpg")
        Image.new("RGB", (10, 10)).save(path)
    return PageRecord(page_id=pid, image_hash=pid * 4, image_path=path, source_file="notes.pdf", page_num=num)


class FakeLLM(VisionLLM):
    def __init__(self, chunks: list[str]):
        super().__init__(max_images=3)
        self.chunks = chunks
        self.seen_images = 0

    def generate(self, prompt, images=None, json_mode=False, system=None, max_tokens=1024, temperature=0.2):
        return "".join(self.chunks)

    def stream(self, prompt, images=None, system=None, max_tokens=1024, temperature=0.2) -> Iterator[str]:
        self.seen_images = len(images or [])
        yield from self.chunks


def test_rewriter_handles_split_tags():
    pages = [RetrievedPage(page=_page("a", 3), score=1), RetrievedPage(page=_page("b", 7), score=0.5)]
    rw = CitationRewriter(pages)
    out = "".join(rw.feed(c) for c in ["Speed is distance [", "P2] over time [P", "1]. Bad [P9]."]) + rw.flush()
    assert out == "Speed is distance (see Page 7 of notes.pdf) over time (see Page 3 of notes.pdf). Bad ."
    assert rw.cited == ["b", "a"]


def test_tutor_caps_images_and_cites(tmp_path):
    pages = [RetrievedPage(page=_page(c, i, tmp_path), score=5 - i) for i, c in enumerate("abcde", 1)]
    llm = FakeLLM(["Answer [P1]", " and [P3]."])
    res = TutorAgent(llm).answer("q", pages)
    assert llm.seen_images == 3
    assert res.found and res.cited_page_ids == ["a", "c"]


def test_tutor_not_found(tmp_path):
    pages = [RetrievedPage(page=_page("a", 1, tmp_path), score=1)]
    res = TutorAgent(FakeLLM([NOT_FOUND, " The page covers vectors."])).answer("q", pages)
    assert not res.found and res.cited_page_ids == []


def test_merge_hits_dedupes_and_caps():
    a, b, c = _page("a", 1), _page("b", 2), _page("c", 3)
    merged = merge_hits([(a, 9.0), (b, 7.0)], [(b, 8.0), (c, 6.0)], max_pages=2)
    assert [(m.page.page_id, m.score) for m in merged] == [("a", 9.0), ("b", 8.0)]
    assert not merged[1].via_weak_topic  # b was a primary hit too
