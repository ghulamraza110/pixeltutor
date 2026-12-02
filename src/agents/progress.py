"""Progress agent: records quiz attempts, computes per-topic mastery, schedules SM-2 reviews."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime

from pydantic import BaseModel
from sqlalchemy.engine import Engine
from sqlmodel import Session, func, select

from src.agents.quiz import MCQ, Flashcard
from src.db.models import Attempt, ReviewCard, utcnow
from src.utils.spaced_repetition import SM2State, mastery, next_due, quality_from_answer, sm2

QuizItem = MCQ | Flashcard


def item_key(item: QuizItem) -> str:
    """Stable id for a question, so the same question asked again updates the same SM-2 card."""
    text = item.question if isinstance(item, MCQ) else item.front
    kind = "mcq" if isinstance(item, MCQ) else "flashcard"
    raw = f"{kind}|{' '.join(text.lower().split())}|{item.source_page_id}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


class TopicMastery(BaseModel):
    topic: str
    mastery: float
    attempts: int
    correct: int
    last_seen: datetime


class DueReview(BaseModel):
    item_key: str
    topic: str
    due_at: datetime
    interval: int
    item: QuizItem


class ProgressReport(BaseModel):
    user_id: str
    total_attempts: int
    accuracy: float  # 0..1, all time
    topics: list[TopicMastery]  # weakest first
    due_now: int
    weak_topics: list[str]


class ProgressAgent:
    # 0.6: one correct answer (~0.67) is not "weak", one wrong answer (~0.33) is; topics left
    # unpractised decay back toward the 0.5 prior and become weak again.
    def __init__(self, engine: Engine, weak_threshold: float = 0.6):
        self.engine = engine
        self.weak_threshold = weak_threshold

    # ---- writes -------------------------------------------------------------------------

    def record_attempt(
        self,
        user_id: str,
        item: QuizItem,
        correct: bool,
        quality: int | None = None,
        now: datetime | None = None,
    ) -> ReviewCard:
        """Log the answer and advance that question's SM-2 schedule. Returns the updated card."""
        now = now or utcnow()
        q = quality if quality is not None else quality_from_answer(correct)
        key = item_key(item)
        kind = "mcq" if isinstance(item, MCQ) else "flashcard"
        text = item.question if isinstance(item, MCQ) else item.front

        with Session(self.engine) as s:
            s.add(Attempt(user_id=user_id, item_key=key, kind=kind, question=text, topic=item.topic,
                          page_id=item.source_page_id, correct=correct, quality=q, created_at=now))
            card = s.exec(select(ReviewCard).where(ReviewCard.user_id == user_id, ReviewCard.item_key == key)).first()
            if card is None:
                card = ReviewCard(user_id=user_id, item_key=key, kind=kind, topic=item.topic,
                                  page_id=item.source_page_id, payload=item.model_dump_json())
            st = sm2(SM2State(card.repetitions, card.interval, card.easiness), q)
            card.repetitions, card.interval, card.easiness = st.repetitions, st.interval, st.easiness
            card.due_at = next_due(now, st)
            card.last_reviewed = now
            s.add(card)
            s.commit()
            s.refresh(card)
            return card

    # ---- reads --------------------------------------------------------------------------

    def topic_mastery(self, user_id: str, now: datetime | None = None) -> list[TopicMastery]:
        """All practiced topics, weakest first."""
        now = now or utcnow()
        with Session(self.engine) as s:
            rows = s.exec(select(Attempt.topic, Attempt.correct, Attempt.created_at)
                          .where(Attempt.user_id == user_id)).all()
        by_topic: dict[str, list[tuple[bool, datetime]]] = defaultdict(list)
        for topic, correct, when in rows:
            by_topic[topic].append((correct, when))
        out = [
            TopicMastery(topic=t, mastery=round(mastery(atts, now), 3), attempts=len(atts),
                         correct=sum(c for c, _ in atts), last_seen=max(w for _, w in atts))
            for t, atts in by_topic.items()
        ]
        return sorted(out, key=lambda m: (m.mastery, -m.attempts))

    def known_topics(self, user_id: str) -> list[str]:
        """Topic names this user has practiced, most-practiced first (fed to the Quiz agent for reuse)."""
        with Session(self.engine) as s:
            rows = s.exec(select(Attempt.topic, func.count()).where(Attempt.user_id == user_id)
                          .group_by(Attempt.topic).order_by(func.count().desc())).all()
        return [t for t, _ in rows]

    def get_weak_topics(self, user_id: str, n: int = 3, now: datetime | None = None) -> list[str]:
        """Up to n practiced topics with mastery below the threshold, weakest first."""
        return [m.topic for m in self.topic_mastery(user_id, now) if m.mastery < self.weak_threshold][:n]

    def get_due_reviews(self, user_id: str, limit: int = 20, now: datetime | None = None) -> list[DueReview]:
        """Cards whose SM-2 due date has passed, most overdue first, ready to re-ask without the LLM."""
        now = now or utcnow()
        with Session(self.engine) as s:
            cards = s.exec(select(ReviewCard)
                           .where(ReviewCard.user_id == user_id, ReviewCard.due_at <= now)
                           .order_by(ReviewCard.due_at).limit(limit)).all()
        out = []
        for c in cards:
            model = MCQ if c.kind == "mcq" else Flashcard
            out.append(DueReview(item_key=c.item_key, topic=c.topic, due_at=c.due_at, interval=c.interval,
                                 item=model.model_validate(json.loads(c.payload))))
        return out

    def report(self, user_id: str, now: datetime | None = None) -> ProgressReport:
        now = now or utcnow()
        with Session(self.engine) as s:
            total = s.exec(select(func.count()).select_from(Attempt).where(Attempt.user_id == user_id)).one()
            right = s.exec(select(func.count()).select_from(Attempt)
                           .where(Attempt.user_id == user_id, Attempt.correct == True)).one()  # noqa: E712
            due = s.exec(select(func.count()).select_from(ReviewCard)
                         .where(ReviewCard.user_id == user_id, ReviewCard.due_at <= now)).one()
        topics = self.topic_mastery(user_id, now)
        return ProgressReport(
            user_id=user_id, total_attempts=total, accuracy=(right / total) if total else 0.0,
            topics=topics, due_now=due,
            weak_topics=[m.topic for m in topics if m.mastery < self.weak_threshold][:3],
        )
