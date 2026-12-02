"""End-to-end graph runs with fake agents: no models, no network."""
import json
from datetime import timedelta

from PIL import Image

from src.agents.progress import ProgressAgent
from src.agents.quiz import MCQ, QuizAgent
from src.agents.retriever import RetrievedPage
from src.agents.tutor import TutorAgent
from src.db.models import make_engine, utcnow
from src.graph.workflow import Deps, build_graph, initial_state
from src.ingest.loader import PageRecord
from src.llm.base import VisionLLM


class FakeLLM(VisionLLM):
    def __init__(self):
        super().__init__(max_images=3)
        self.generate_calls = 0

    def generate(self, prompt, images=None, json_mode=False, system=None, max_tokens=1024, temperature=0.2):
        self.generate_calls += 1
        item = {"question": "What is displacement?", "options": ["Change in position", "Path", "Speed", "Time"],
                "correct_index": 0, "explanation": "By definition.", "topic": "displacement", "source_page": "P1"}
        return json.dumps({"items": [item]})

    def stream(self, prompt, images=None, system=None, max_tokens=1024, temperature=0.2):
        yield from ["Displacement is ", "change in position [P1]."]


class FakeRetriever:
    def __init__(self, page):
        self.page, self.calls = page, []

    def retrieve(self, query, filters=None, weak_topics=None, top_k=None):
        self.calls.append((query, weak_topics))
        self.filters = filters
        return [RetrievedPage(page=self.page, score=9.0)] if self.page else []


def _setup(tmp_path, with_pages=True):
    path = tmp_path / "p.jpg"
    Image.new("RGB", (10, 10)).save(path)
    page = PageRecord(page_id="p1", image_hash="h", image_path=str(path), source_file="notes.pdf", page_num=3)
    llm = FakeLLM()
    deps = Deps(llm=llm, router_llm=None, progress=ProgressAgent(make_engine(":memory:")),
                retriever=FakeRetriever(page if with_pages else None), tutor=TutorAgent(llm), quiz_agent=QuizAgent(llm))
    return deps, build_graph(deps), llm


def test_explain_streams_tokens_and_cites(tmp_path):
    deps, graph, _ = _setup(tmp_path)
    tokens, final = [], None
    for mode, chunk in graph.stream(initial_state("u", "Explain displacement"), stream_mode=["custom", "values"]):
        if mode == "custom":
            tokens.append(chunk["token"])
        else:
            final = chunk
    assert final["intent"] == "explain" and not final.get("error")
    assert "".join(tokens) == final["answer"].answer
    assert "(see Page 3 of notes.pdf)" in final["answer"].answer
    assert final["answer"].cited_page_ids == ["p1"]


def test_quiz_uses_topic_and_weak_topics_feed_explain(tmp_path):
    deps, graph, _ = _setup(tmp_path)
    out = graph.invoke(initial_state("u", "give me 1 mcq about displacement"))
    assert out["intent"] == "quiz" and len(out["quiz"].items) == 1
    assert deps.retriever.calls[-1] == ("displacement", None)

    deps.progress.record_attempt("u", out["quiz"].items[0], correct=False)
    graph.invoke(initial_state("u", "what is velocity?"))
    assert deps.retriever.calls[-1] == ("what is velocity?", ["displacement"])  # weak-topic boost


def test_revise_returns_due_cards_without_llm(tmp_path):
    deps, graph, llm = _setup(tmp_path)
    q = MCQ(question="What is speed?", options=["a", "b", "c", "d"], correct_index=0, explanation="x",
            topic="speed", source_page_id="p1")
    deps.progress.record_attempt("u", q, correct=False, now=utcnow() - timedelta(days=2))
    out = graph.invoke(initial_state("u", "let's revise"))
    assert [d.item.question for d in out["due_reviews"]] == ["What is speed?"]
    assert out.get("quiz") is None and llm.generate_calls == 0


def test_revise_with_nothing_due_quizzes_weak_topics(tmp_path):
    deps, graph, _ = _setup(tmp_path)
    q = MCQ(question="What is speed?", options=["a", "b", "c", "d"], correct_index=0, explanation="x",
            topic="speed", source_page_id="p1")
    deps.progress.record_attempt("u", q, correct=False)  # weak, but due tomorrow
    out = graph.invoke(initial_state("u", "revise"))
    assert out["quiz"] is not None and deps.retriever.calls[-1][0] == "speed"


def test_preset_intent_skips_router(tmp_path):
    deps, graph, _ = _setup(tmp_path)
    out = graph.invoke(initial_state("u", "", intent="quiz", topic="displacement", n=1, quiz_kind="mcq"))
    assert out["routed_by"] == "preset" and len(out["quiz"].items) == 1
    assert deps.retriever.calls[-1] == ("displacement", None)


def test_search_is_always_limited_to_the_users_own_pages(tmp_path):
    deps, graph, _ = _setup(tmp_path)
    # Even a caller trying to pass another owner only gets its own library.
    graph.invoke(initial_state("ali", "explain osmosis", {"source_file": "bio.pdf", "owner": "sara"}))
    assert deps.retriever.filters == {"source_file": "bio.pdf", "owner": "ali"}


def test_file_quiz_ignores_weak_topics_from_other_subjects(tmp_path):
    deps, graph, _ = _setup(tmp_path)
    q = MCQ(question="What is speed?", options=["a", "b", "c", "d"], correct_index=0, explanation="x",
            topic="speed", source_page_id="p1")
    deps.progress.record_attempt("u", q, correct=False)  # 'speed' is now weak
    out = graph.invoke(initial_state("u", "mcq on bio.pdf", {"source_file": "bio.pdf"}, intent="quiz",
                                     n=1, use_weak_topics=False))
    assert out["quiz"] is not None
    assert deps.retriever.calls[-1][0] == "key concepts, definitions and formulas"


def test_progress_report(tmp_path):
    _, graph, _ = _setup(tmp_path)
    out = graph.invoke(initial_state("u", "how am I doing?"))
    assert out["intent"] == "progress" and out["report"].total_attempts == 0


def test_errors_end_gracefully(tmp_path):
    _, graph, _ = _setup(tmp_path, with_pages=False)
    out = graph.invoke(initial_state("u", "Explain displacement"))
    assert "No pages found" in out["error"]
    out = graph.invoke(initial_state("u", "quiz me"))
    assert "Nothing to quiz on" in out["error"]
