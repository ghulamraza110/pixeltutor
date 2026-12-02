"""LangGraph state shared by all nodes."""
from __future__ import annotations

from typing import Any, Literal, TypedDict

Intent = Literal["explain", "quiz", "revise", "progress"]


class Filters(TypedDict, total=False):
    """Narrow the search inside the user's own library (the owner filter is always added by the graph)."""
    subject: str
    chapter: str
    source_file: str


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
    fresh: bool  # skip the quiz cache
    use_weak_topics: bool  # default True; False = quiz the chosen file as a whole, not the weak topics
    routed_by: Literal["rules", "llm", "default"]
    # set by agents
    weak_topics: list[str]
    due_reviews: list[Any]  # list[DueReview]
    retrieved_pages: list[Any]  # list[RetrievedPage]
    answer: Any  # TutorAnswer
    quiz: Any  # Quiz
    report: Any  # ProgressReport
    error: str | None
