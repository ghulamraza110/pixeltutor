from datetime import UTC, datetime, timedelta

from src.agents.progress import ProgressAgent, item_key
from src.agents.quiz import MCQ, Flashcard
from src.db.models import make_engine

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def _mcq(q: str, topic: str) -> MCQ:
    return MCQ(question=q, options=["a", "b", "c", "d"], correct_index=0,
               explanation="because", topic=topic, source_page_id="p1")


def _agent() -> ProgressAgent:
    return ProgressAgent(make_engine(":memory:"))


def test_mastery_per_topic_and_weak_topics():
    agent = _agent()
    for i in range(4):
        agent.record_attempt("u1", _mcq(f"Vectors question {i}?", "Vectors"), correct=True, now=NOW)
    for i in range(4):
        agent.record_attempt("u1", _mcq(f"Acceleration question {i}?", "acceleration"), correct=i == 0, now=NOW)

    topics = {m.topic: m for m in agent.topic_mastery("u1", NOW)}
    assert topics["vectors"].attempts == 4 and topics["vectors"].correct == 4
    assert topics["vectors"].mastery > 0.8
    assert topics["acceleration"].mastery < 0.4
    assert agent.get_weak_topics("u1", n=3, now=NOW) == ["acceleration"]


def test_users_are_separate():
    agent = _agent()
    agent.record_attempt("u1", _mcq("What is speed?", "speed"), correct=False, now=NOW)
    assert agent.topic_mastery("u2", NOW) == []
    assert agent.get_weak_topics("u2") == []


def test_due_reviews_follow_sm2():
    agent = _agent()
    q = _mcq("What is displacement?", "displacement")
    card = agent.record_attempt("u1", q, correct=True, now=NOW)
    assert card.interval == 1 and card.due_at == NOW + timedelta(days=1)

    assert agent.get_due_reviews("u1", now=NOW) == []
    [due] = agent.get_due_reviews("u1", now=NOW + timedelta(days=1))
    assert due.item.question == q.question  # stored question can be re-asked without the LLM

    # Correct again -> same card (not a duplicate), interval 6 days
    card = agent.record_attempt("u1", q, correct=True, now=NOW + timedelta(days=1))
    assert card.interval == 6 and card.repetitions == 2
    # Wrong -> back to tomorrow
    card = agent.record_attempt("u1", q, correct=False, now=NOW + timedelta(days=7))
    assert card.interval == 1 and card.repetitions == 0


def test_flashcards_and_report():
    agent = _agent()
    fc = Flashcard(front="Scalar", back="Magnitude only", topic="scalars", source_page_id="p2")
    agent.record_attempt("u1", fc, correct=True, now=NOW)
    agent.record_attempt("u1", _mcq("Q about vectors?", "vectors"), correct=False, now=NOW)
    rep = agent.report("u1", now=NOW + timedelta(days=2))
    assert rep.total_attempts == 2 and rep.accuracy == 0.5
    assert rep.due_now == 2
    assert rep.weak_topics == ["vectors"]


def test_item_key_ignores_case_and_spacing():
    assert item_key(_mcq("What  is speed?", "s")) == item_key(_mcq("what is SPEED?", "s"))
