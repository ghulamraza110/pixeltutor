"""SQLite schema (SQLModel) for quiz attempts and spaced-repetition cards."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import UniqueConstraint
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool
from sqlmodel import Field, SQLModel, create_engine


def utcnow() -> datetime:
    """Timezone-aware UTC. SQLModel's datetime type requires aware values and returns them in UTC."""
    return datetime.now(UTC)


class Attempt(SQLModel, table=True):
    """One answer to one question (append-only log)."""

    id: int | None = Field(default=None, primary_key=True)
    user_id: str = Field(index=True)
    item_key: str = Field(index=True)
    kind: str  # mcq | flashcard
    question: str
    topic: str = Field(index=True)
    page_id: str
    correct: bool
    quality: int  # SM-2 quality 0-5
    created_at: datetime = Field(default_factory=utcnow, index=True)


class ReviewCard(SQLModel, table=True):
    """SM-2 schedule for one question per user. `payload` holds the question JSON so
    revision quizzes can be re-asked without calling the LLM."""

    __table_args__ = (UniqueConstraint("user_id", "item_key"),)

    id: int | None = Field(default=None, primary_key=True)
    user_id: str = Field(index=True)
    item_key: str
    kind: str
    topic: str = Field(index=True)
    page_id: str
    payload: str  # JSON of the MCQ / Flashcard
    repetitions: int = 0
    interval: int = 0
    easiness: float = 2.5
    due_at: datetime = Field(default_factory=utcnow, index=True)
    last_reviewed: datetime | None = None


def make_engine(db_path: Path | str) -> Engine:
    """`:memory:` works for tests. check_same_thread=False because Streamlit uses worker threads."""
    args = {"connect_args": {"check_same_thread": False}}
    if str(db_path) == ":memory:":
        url = "sqlite://"
        args["poolclass"] = StaticPool  # one shared in-memory DB across sessions
    else:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{Path(db_path).as_posix()}"
    engine = create_engine(url, **args)
    SQLModel.metadata.create_all(engine)
    return engine
