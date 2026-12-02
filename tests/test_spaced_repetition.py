from datetime import UTC, datetime, timedelta

import pytest

from src.utils.spaced_repetition import MIN_EF, SM2State, mastery, next_due, quality_from_answer, sm2

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def test_sm2_intervals_grow_1_6_then_times_ef():
    s = SM2State()
    s = sm2(s, 4)
    assert (s.repetitions, s.interval) == (1, 1)
    s = sm2(s, 4)
    assert (s.repetitions, s.interval) == (2, 6)
    s = sm2(s, 4)
    assert s.repetitions == 3 and s.interval == round(6 * s.easiness) or s.interval == 15


def test_sm2_quality_4_keeps_ef_and_5_raises_it():
    assert sm2(SM2State(), 4).easiness == pytest.approx(2.5)
    assert sm2(SM2State(), 5).easiness == pytest.approx(2.6)


def test_sm2_wrong_answer_resets_and_lowers_ef():
    s = SM2State(repetitions=4, interval=30, easiness=2.5)
    s2 = sm2(s, 1)
    assert (s2.repetitions, s2.interval) == (0, 1)
    assert s2.easiness < 2.5


def test_sm2_ef_never_below_minimum():
    s = SM2State()
    for _ in range(20):
        s = sm2(s, 0)
    assert s.easiness == MIN_EF


def test_sm2_rejects_bad_quality():
    with pytest.raises(ValueError):
        sm2(SM2State(), 6)


def test_quality_mapping_and_due_date():
    assert quality_from_answer(True) == 4
    assert quality_from_answer(True, hard=True) == 3
    assert quality_from_answer(False) == 1
    assert next_due(NOW, SM2State(interval=6)) == NOW + timedelta(days=6)


def test_mastery_no_attempts_is_prior():
    assert mastery([], NOW) == 0.5


def test_mastery_bounds_and_direction():
    good = [(True, NOW)] * 10
    bad = [(False, NOW)] * 10
    assert 0.9 < mastery(good, NOW) < 1.0
    assert 0.0 < mastery(bad, NOW) < 0.1


def test_mastery_one_answer_does_not_swing_to_extremes():
    assert 0.6 < mastery([(True, NOW)], NOW) < 0.7  # (1 + 1) / (1 + 2)


def test_mastery_recent_answers_weigh_more():
    old_wrong_recent_right = [(False, NOW - timedelta(days=28)), (True, NOW)]
    old_right_recent_wrong = [(True, NOW - timedelta(days=28)), (False, NOW)]
    assert mastery(old_wrong_recent_right, NOW) > mastery(old_right_recent_wrong, NOW)
