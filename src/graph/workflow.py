"""LangGraph workflow: router -> agents.

    explain  -> weak_topics -> retriever -> tutor
    quiz     -> weak_topics -> retriever -> quiz
    revise   -> due_reviews -> (cards due? END : weak_topics -> retriever -> quiz)
    progress -> report

Agents are created lazily (see Deps), so e.g. a "progress" request never loads the embedding model.
The tutor node streams tokens through LangGraph's custom stream: graph.stream(..., stream_mode=["custom", "values"]).
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from functools import cached_property, wraps
from typing import Any

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from config import Settings, get_settings
from src.graph.router import route
from src.graph.state import TutorState

log = logging.getLogger(__name__)


class Deps:
    """Holds the agents. Pass ready-made objects (tests, Streamlit cache) or let them be built on first use."""

    def __init__(self, settings: Settings | None = None, **overrides: Any):
        self.settings = settings or get_settings()
        for name, value in overrides.items():
            # Pre-filling the instance dict short-circuits the cached_property below.
            self.__dict__[name] = value

    @cached_property
    def llm(self):
        from src.llm import get_llm

        return get_llm(self.settings)

    @cached_property
    def router_llm(self):
        return self.llm

    @cached_property
    def progress(self):
        from src.services import make_progress

        return make_progress(self.settings)

    @cached_property
    def retriever(self):
        from src.agents.retriever import RetrieverAgent
        from src.services import make_embedder, make_index

        s = self.settings
        return RetrieverAgent(make_embedder(s), make_index(s), top_k=s.top_k, max_pages=s.max_pages)

    @cached_property
    def tutor(self):
        from src.agents.tutor import TutorAgent

        return TutorAgent(self.llm)

    @cached_property
    def quiz_agent(self):
        from src.agents.quiz import QuizAgent
        from src.utils.quiz_cache import QuizCache

        return QuizAgent(self.llm, QuizCache(self.settings.data_dir / "cache" / "quizzes"))


def _safe(fn: Callable[[TutorState], dict]) -> Callable[[TutorState], dict]:
    """A failing node ends the run with a readable `error` instead of crashing the app."""

    @wraps(fn)
    def wrapper(state: TutorState) -> dict:
        try:
            return fn(state)
        except Exception as e:  # noqa: BLE001
            log.exception("node %s failed", fn.__name__)
            return {"error": f"{type(e).__name__}: {e}"}

    return wrapper


def build_graph(deps: Deps):
    def router(state: TutorState) -> dict:
        r = route(state["user_input"], deps.router_llm)
        log.info("routed %r -> %s (%s)", state["user_input"][:60], r.intent, r.routed_by)
        return {"intent": r.intent, "topic": r.topic, "n": r.n, "quiz_kind": r.quiz_kind, "routed_by": r.routed_by,
                "error": None}

    @_safe
    def weak_topics(state: TutorState) -> dict:
        return {"weak_topics": deps.progress.get_weak_topics(state["user_id"], n=3)}

    @_safe
    def due_reviews(state: TutorState) -> dict:
        return {"due_reviews": deps.progress.get_due_reviews(state["user_id"], limit=state.get("n") or 10)}

    def _quiz_focus(state: TutorState) -> str | None:
        return state.get("topic") or (", ".join(state.get("weak_topics") or []) or None)

    @_safe
    def retriever(state: TutorState) -> dict:
        f = state.get("filters") or {}
        weak = state.get("weak_topics") or []
        if state["intent"] == "explain":
            query, boost = state["user_input"], weak
        else:
            focus = _quiz_focus(state)
            query = focus or (f"key concepts in {f['chapter']}" if f.get("chapter") else None)
            if not query:
                if state["intent"] == "revise":
                    return {"error": "Nothing is due for review and you have no weak topics yet. "
                                     "Take a quiz first, e.g. 'quiz me on vectors'."}
                return {"error": "Nothing to quiz on yet: name a topic (e.g. 'quiz me on vectors') or pick a chapter."}
            boost = None  # the focus already is the topic / weak topics
        pages = deps.retriever.retrieve(query, f.get("subject"), f.get("chapter"), boost)
        if not pages:
            return {"retrieved_pages": [], "error": "No pages found. Upload and index some notes first."}
        return {"retrieved_pages": pages}

    @_safe
    def tutor(state: TutorState) -> dict:
        write = get_stream_writer()
        chunks, box = deps.tutor.stream_with_result(state["user_input"], state["retrieved_pages"])
        for c in chunks:
            write({"token": c})
        return {"answer": box.result}

    @_safe
    def quiz(state: TutorState) -> dict:
        q = deps.quiz_agent.generate(
            state["retrieved_pages"], n=state.get("n") or 5, kind=state.get("quiz_kind") or "mcq",
            focus=_quiz_focus(state), known_topics=deps.progress.known_topics(state["user_id"]),
        )
        return {"quiz": q}

    @_safe
    def report(state: TutorState) -> dict:
        return {"report": deps.progress.report(state["user_id"])}

    # ---- edges ------------------------------------------------------------------------
    def ok_or_end(next_node: str) -> Callable[[TutorState], str]:
        return lambda s: END if s.get("error") else next_node

    def after_retriever(state: TutorState) -> str:
        if state.get("error"):
            return END
        return "tutor" if state["intent"] == "explain" else "quiz"

    def after_due(state: TutorState) -> str:
        if state.get("error") or state.get("due_reviews"):
            return END  # due cards are re-asked as-is: no retrieval, no LLM call
        return "weak_topics"  # nothing due -> fresh quiz on weak topics

    g = StateGraph(TutorState)
    for name, fn in [("router", router), ("weak_topics", weak_topics), ("due_reviews", due_reviews),
                     ("retriever", retriever), ("tutor", tutor), ("quiz", quiz), ("report", report)]:
        g.add_node(name, fn)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", lambda s: s["intent"],
                            {"explain": "weak_topics", "quiz": "weak_topics", "revise": "due_reviews", "progress": "report"})
    g.add_conditional_edges("weak_topics", ok_or_end("retriever"), ["retriever", END])
    g.add_conditional_edges("due_reviews", after_due, ["weak_topics", END])
    g.add_conditional_edges("retriever", after_retriever, ["tutor", "quiz", END])
    g.add_edge("tutor", END)
    g.add_edge("quiz", END)
    g.add_edge("report", END)
    return g.compile()


def initial_state(user_id: str, text: str, subject: str | None = None, chapter: str | None = None) -> TutorState:
    filters = {k: v for k, v in (("subject", subject), ("chapter", chapter)) if v}
    return {"user_id": user_id, "user_input": text, "filters": filters}
