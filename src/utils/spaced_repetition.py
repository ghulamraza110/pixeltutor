"""SM-2 spaced repetition (SuperMemo 2) and a recency-weighted mastery score."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

MIN_EF = 1.3


@dataclass(frozen=True)
class SM2State:
    repetitions: int = 0  # successful reviews in a row
    interval: int = 0  # days until next review
    easiness: float = 2.5  # EF


def sm2(state: SM2State, quality: int) -> SM2State:
    """One SM-2 step. quality: 0-5 (>=3 means recalled correctly).

    - correct: interval 1 -> 6 -> previous*EF; repetitions += 1
    - wrong:   repetitions reset, review again tomorrow
    - EF moves up for easy answers, down for hard ones, never below 1.3
    """
    if not 0 <= quality <= 5:
        raise ValueError("quality must be 0..5")
    if quality >= 3:
        if state.repetitions == 0:
            interval = 1
        elif state.repetitions == 1:
            interval = 6
        else:
            interval = round(state.interval * state.easiness)
        reps = state.repetitions + 1
    else:
        reps, interval = 0, 1
    ef = state.easiness + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
    return SM2State(repetitions=reps, interval=interval, easiness=max(MIN_EF, ef))


def quality_from_answer(correct: bool, hard: bool = False) -> int:
    """Map a binary answer to SM-2 quality: correct=4 (3 if it felt hard), wrong=1."""
    if correct:
        return 3 if hard else 4
    return 1


def next_due(now: datetime, state: SM2State) -> datetime:
    return now + timedelta(days=state.interval)


def mastery(
    attempts: list[tuple[bool, datetime]],
    now: datetime,
    half_life_days: float = 7.0,
    prior: float = 0.5,
    prior_weight: float = 2.0,
) -> float:
    """Recency-weighted share of correct answers, in 0..1.

    Each attempt's weight halves every `half_life_days`, so recent results matter most.
    A Bayesian prior (`prior_weight` virtual attempts at `prior`) keeps 1-2 lucky/unlucky
    answers from swinging a topic to 0 or 1.
    """
    num = prior * prior_weight
    den = prior_weight
    for correct, when in attempts:
        age = max(0.0, (now - when).total_seconds() / 86400)
        w = math.pow(0.5, age / half_life_days)
        num += w * (1.0 if correct else 0.0)
        den += w
    return num / den
