import numpy as np
import pandas as pd

from budget_guard import issue_alerts


def sample():
    clock = pd.date_range(
        "2013-12-03 23:20", periods=18, freq="10min", tz="Europe/Rome"
    )
    obs = pd.DataFrame(0.0, index=clock, columns=[7, 3])
    scores = obs.copy()
    return (
        obs,
        scores,
        pd.Series(1.0, index=obs.columns),
        pd.Series(0.5, index=clock.normalize().unique()),
    )


def test_hold_until_maturity_and_never_release_false():
    obs, scores, cutoffs, schedule = sample()
    # Midnight starts a new allowance. An unresolved alert from yesterday
    # cannot consume it or later release more capacity into the new day.
    scores.iloc[[0, 4, 5, 7, 10, 11], :] = 1
    obs.iloc[2, 1] = 2
    issued = issue_alerts(obs, scores, cutoffs, schedule, daily_slots=1)
    assert np.flatnonzero(issued.any(axis=1)).tolist() == [0, 4]
    assert issued.iloc[0, 1] and issued.iloc[4, 0]
    obs.iloc[6, 0] = 2
    issued = issue_alerts(obs, scores, cutoffs, schedule, daily_slots=1)
    assert np.flatnonzero(issued.any(axis=1)).tolist() == [0, 4, 10]
    assert issued.iloc[10, 1]


def test_future_mutation_and_incomplete_feedback():
    obs, scores, cutoffs, schedule = sample()
    scores.iloc[4:, 0] = 1
    obs.iloc[5, 0] = 2
    obs.iloc[7, 0] = np.nan
    issued = issue_alerts(obs, scores, cutoffs, schedule, daily_slots=1)
    assert issued.sum().sum() == 1
    future = obs.copy()
    future.iloc[7:, :] = 5
    changed = issue_alerts(future, scores, cutoffs, schedule, daily_slots=1)
    pd.testing.assert_frame_equal(issued.iloc[:7], changed.iloc[:7])
