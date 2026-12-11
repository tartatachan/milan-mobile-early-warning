"""Synthetic clock and reservation boundary checks for the single-tick controller."""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from src.policy.stream import FeedbackController, HORIZON, REFERENCE_BINS

MIDNIGHT = int(datetime(2013, 12, 24, tzinfo=ZoneInfo("Europe/Rome")).timestamp())


def calibrated(cells, hist_scores, static=0.8):
    hist_scores = np.asarray(hist_scores, dtype=float)
    origin = MIDNIGHT - 600 * len(hist_scores)
    return FeedbackController(cells, np.ones(len(cells)), static).calibrate(
        np.arange(origin, MIDNIGHT, 600), np.zeros_like(hist_scores), hist_scores
    )


def test_hourly_threshold_uses_no_pending_calibration_scores():
    p = calibrated([10], [[0.10]] * 6 + [[0.99]] * 6)
    # Exactly six negatives have matured before the first deployed bin.
    first = p.push(MIDNIGHT, [0], [0])
    assert first.hourly_update and not first.daily_feedback
    assert first.threshold == pytest.approx(0.10) and p.p0 == 0.05
    for i in range(1, 7):
        result = p.push(MIDNIGHT + i * 600, [0], [0])
    assert result.hourly_update and result.threshold == pytest.approx(0.99)
    assert len(p.pending) == HORIZON


@pytest.mark.parametrize("missing_before_high,expected_new", [(False, [13]), (True, [])])
def test_refund_requires_all_observations_and_a_confirmed_hit(missing_before_high, expected_new):
    cells = np.arange(13, 0, -1)
    p = calibrated(cells, np.full((144, 13), 0.25))
    out = p.push(MIDNIGHT, np.zeros(13), np.ones(13))
    assert out.cells.tolist() == list(range(1, 13))
    for i in range(1, 6):
        x = np.zeros(13)
        if missing_before_high and i == 1:
            x[cells == 1] = np.nan
        assert not p.push(MIDNIGHT + 600 * i, x, np.zeros(13)).cells.size
    x = np.zeros(13)
    x[cells == 1] = 2
    score = np.zeros(13)
    score[cells == 13] = 1
    assert p.push(MIDNIGHT + 3600, x, score).cells.tolist() == expected_new


def test_midnight_cohort_settles_before_daily_review_and_history_is_bounded():
    p = calibrated([17, 29], np.full((7 * 144, 2), 0.3))
    for i in range(150):
        score = [1.0, 0.0] if i == 143 else [0.0, 0.0]
        x = [2.0, 0.0] if i == 149 else [0.0, 0.0]
        decision = p.push(MIDNIGHT + 600 * i, x, score)
        assert not decision.daily_feedback
    current = p.push(MIDNIGHT + 600 * 150, [0.0, 0.0], [0.0, 0.0])
    assert current.daily_feedback and current.hourly_update
    prev = p.accounts[datetime.fromtimestamp(MIDNIGHT, ZoneInfo("Europe/Rome")).date()]
    assert prev.false_alerts == 0 and prev.occupied == 0 and prev.exposed.all()
    assert current.tail == pytest.approx(min(0.05, 4 * p.p0, p.p0 * np.exp(0.5)))
    assert len(p.reference) == REFERENCE_BINS
    with pytest.raises(ValueError, match="consecutive"):
        p.push(MIDNIGHT + 600 * 150, [0.0, 0.0], [0.0, 0.0])


def test_bad_calibration_does_not_partly_initialize_controller():
    cells = np.array([1, 2])
    controller = FeedbackController(cells, np.ones(2), 0.8)
    timestamps = np.arange(MIDNIGHT - 8 * 600, MIDNIGHT, 600)
    activity = np.zeros((len(timestamps), len(cells)))
    scores = np.full_like(activity, 0.2)
    invalid = scores.copy()
    invalid[-1, 0] = np.nan
    with pytest.raises(ValueError):
        controller.calibrate(timestamps, activity, invalid)
    assert controller.next_time is None
    assert not controller.pending
    controller.calibrate(timestamps, activity, scores)
    assert controller.push(MIDNIGHT, activity[0], scores[0]).hourly_update
