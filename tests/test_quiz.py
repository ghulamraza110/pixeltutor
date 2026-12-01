import json
import random

from PIL import Image

from src.agents.quiz import MCQ, Flashcard, QuizAgent, normalize_topic, parse_items
from src.agents.retriever import RetrievedPage
from src.ingest.loader import PageRecord
from src.llm.base import VisionLLM
from src.utils.quiz_cache import QuizCache

PAGES = ["aaaa", "bbbb"]


def _mcq(**kw):
    item = {
        "question": "What is displacement?",
        "options": ["Change in position", "Total path length", "Speed", "Time taken"],
        "correct_index": 0,
        "explanation": "Displacement is the change in position.",
        "topic": "  Displacement ",
        "source_page": "P2",
    }
    item.update(kw)
    return item


def test_valid_mcq_maps_page_and_keeps_correct_answer_after_shuffle():
    raw = json.dumps({"items": [_mcq()]})
    items, errors = parse_items(raw, "mcq", PAGES, random.Random(1))
    assert errors == []
    [q] = items
    assert isinstance(q, MCQ)
    assert q.source_page_id == "bbbb"
    assert q.topic == "displacement"
    assert q.options[q.correct_index] == "Change in position"


def test_fenced_json_is_accepted():
    raw = "```json\n" + json.dumps({"items": [_mcq()]}) + "\n```"
    items, errors = parse_items(raw, "mcq", PAGES)
    assert len(items) == 1 and not errors


def test_invalid_items_are_reported_not_fatal():
    raw = json.dumps({"items": [
        _mcq(),
        _mcq(options=["a", "b", "c"]),             # only 3 options
        _mcq(correct_index=7),                      # out of range
        _mcq(options=["Same", "same", "x", "y"]),   # duplicate options
        _mcq(source_page="P9"),                     # unknown page
    ]})
    items, errors = parse_items(raw, "mcq", PAGES)
    assert len(items) == 1
    assert len(errors) == 4


def test_broken_json():
    items, errors = parse_items('{"items": [ {"question": ', "mcq", PAGES)
    assert items == [] and "invalid JSON" in errors[0]


def test_flashcard():
    raw = json.dumps({"items": [{"front": "Scalar", "back": "Magnitude only", "topic": "Scalars", "source_page": "P1"}]})
    [card], errors = parse_items(raw, "flashcard", PAGES)
    assert isinstance(card, Flashcard) and card.source_page_id == "aaaa" and not errors


def test_normalize_topic():
    assert normalize_topic("  Newton's   LAWS ") == "newton's laws"


# --- agent-level: retry once, then cache ---------------------------------------------------

class ScriptedLLM(VisionLLM):
    def __init__(self, replies):
        super().__init__(max_images=3)
        self.replies = list(replies)
        self.calls = []  # number of images per call

    def generate(self, prompt, images=None, json_mode=False, system=None, max_tokens=1024, temperature=0.2):
        self.calls.append(len(images or []))
        return self.replies.pop(0)

    def stream(self, *a, **k):
        raise NotImplementedError


def _pages(tmp_path):
    out = []
    for i, pid in enumerate(PAGES, 1):
        path = tmp_path / f"{pid}.jpg"
        Image.new("RGB", (10, 10)).save(path)
        out.append(RetrievedPage(page=PageRecord(page_id=pid, image_hash=pid, image_path=str(path),
                                                 source_file="n.pdf", page_num=i), score=1.0))
    return out


def test_agent_retries_once_without_images_then_caches(tmp_path):
    good = json.dumps({"items": [_mcq(), _mcq(question="What is distance?")]})
    llm = ScriptedLLM(["not json at all", good])
    agent = QuizAgent(llm, QuizCache(tmp_path / "cache"))
    quiz = agent.generate(_pages(tmp_path), n=2)
    assert len(quiz.items) == 2 and not quiz.from_cache
    assert llm.calls == [2, 0]  # first call with both page images, repair call with none

    again = agent.generate(_pages(tmp_path), n=2)
    assert again.from_cache and len(llm.calls) == 2  # no new LLM call
    assert [q.question for q in again.items] == [q.question for q in quiz.items]


def test_large_quiz_is_batched(tmp_path):
    batch1 = json.dumps({"items": [_mcq(question=f"Question number {i}?") for i in range(5)]})
    batch2 = json.dumps({"items": [_mcq(question=f"Question number {i}?") for i in range(5, 7)]})
    llm = ScriptedLLM([batch1, batch2])
    quiz = QuizAgent(llm).generate(_pages(tmp_path), n=7)
    assert len(quiz.items) == 7 and llm.calls == [2, 2]
