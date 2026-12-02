"""LangGraph state shared by all nodes."""
from __future__ import annotations

from typing import Any, Literal, TypedDict

Intent = Literal["explain", "quiz", "revise", "progress"]


class Filters(TypedDict, total=False):
    subject: str
    chapter: str


class TutorState(TypedDict, total=False):
    # inputs
    user_id: str
    user_input: str
    filters: Filters
    # set by the router
    intent: Intent
    topic: str | None  # what to quiz on (quiz intent), extracted from the input
    n: int  # number of quiz items
    quiz_kind: Literal["mcq", "flashcard"]
    routed_by: Literal["rules", "llm", "default"]
    # set by agents
    weak_topics: list[str]
    due_reviews: list[Any]  # list[DueReview]
    retrieved_pages: list[Any]  # list[RetrievedPage]
    answer: Any  # TutorAnswer
    quiz: Any  # Quiz
    report: Any  # ProgressReport
    error: str | None
