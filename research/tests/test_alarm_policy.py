import numpy as np
import pandas as pd
import pytest

from alarm_policy import apply_schedule, fit_threshold, run_policies, threshold_schedule
from evaluation import evaluate, make_targets


def broad(x, start="2013-11-01", ids=None):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    return pd.DataFrame(
        x,
        columns=ids or list(range(x.shape[1])),
        index=pd.date_range(start, periods=len(x), freq="10min", tz="Europe/Rome"),
    )


def test_threshold_selection_is_the_exhaustive_early_hit_optimum():
    rng = np.random.default_rng(21)
    x = broad(rng.normal(size=(512, 3)))
    x.iloc[55:61, 0] = np.nan
    scores = broad(rng.integers(10, size=x.shape) / 10)
    targets = make_targets(x, pd.Series(1.7, index=x.columns))
    budget = 2.0
    finite = np.unique(
        np.quantile(scores.to_numpy()[targets.labels.notna()], np.linspace(0, 1, 101))
    )
    options = list(finite) + [np.inf]
    within = []
    for c in options:
        m, _ = evaluate(scores, targets, c)
        if m["false_alerts_per_grid_day"] <= budget:
            within.append(
                (m["hits_at_least_20min_before_start"], -m["false_alerts"], c)
            )
    assert fit_threshold(scores, targets, budget) == max(within)[2]


def test_late_only_fit_stays_silent():
    # Two real positives immediately before onset earn zero early credit.
    x = broad([0] * 7 + [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0])
    scores = x * 0
    scores.iloc[[6, 19]] = 1.0
    targets = make_targets(x, pd.Series(1.0, index=x.columns))
    late, _ = evaluate(scores, targets, 1.0)
    assert (
        late["false_alerts"] == 0
        and late["hits"] == 2
        and late["hits_at_least_20min_before_start"] == 0
    )
    assert np.isinf(fit_threshold(scores, targets, 0.0))


def test_cooldown_survives_midnight_and_day_threshold_switch():
    x = broad([0] * 30, start="2013-12-01 23:20")
    scores = x * 0
    scores.iloc[3] = 0.75  # 23:50
    scores.iloc[4] = 0.60  # 00:00 clears new threshold, still in cooldown
    scores.iloc[9] = 0.60  # 00:50 can re-arm
    schedule = pd.DataFrame(
        {
            "date": scores.index.normalize().unique(),
            "threshold": [0.7, 0.5],
            "policy": "adaptive",
        }
    )
    m, d = apply_schedule(
        scores, make_targets(x, pd.Series(1.0, index=x.columns)), schedule
    )
    assert m["false_alerts"] == 2
    assert d.alerts_issued.tolist() == [1, 1]


def test_unseen_day_cannot_change_its_own_midnight_cutoff():
    rng = np.random.default_rng(393)
    x = broad(rng.normal(size=(144 * 10, 2)))
    scores = broad(rng.uniform(size=x.shape))
    cutoffs = pd.Series(1.5, index=x.columns)
    release = x.index[8 * 144]
    kwargs = {"val_start": x.index[0], "test_start": release}
    original = threshold_schedule(x, scores, cutoffs, **kwargs)
    x2 = x.copy()
    s2 = scores.copy()
    x2.loc[release:] = -10.0
    s2.loc[release:] = 9999.0
    changed = threshold_schedule(x2, s2, cutoffs, **kwargs)
    pd.testing.assert_frame_equal(
        original[original.date == release], changed[changed.date == release]
    )
    pd.testing.assert_frame_equal(
        original[original.policy == "fixed"], changed[changed.policy == "fixed"]
    )
    adaptive = original[original.policy == "adaptive"]
    assert (adaptive.date == adaptive.fit_end_exclusive).all()
    assert (adaptive.date - adaptive.fit_start == pd.Timedelta(days=7)).all()
    assert original.loc[original.policy == "fixed", "budget"].eq(0.5).all()
    assert adaptive.budget.eq(0.35).all()
    m, daily, issued = run_policies(x, scores, cutoffs, **kwargs)
    pd.testing.assert_frame_equal(original, issued)
    assert len(daily) == 4 and set(m.policy) == {"fixed", "adaptive"}


def test_no_future_window_can_cross_a_fit_boundary_and_gaps_are_explicit():
    x = broad([0.0] * (144 * 9))
    scores = x + 1.0
    cutoffs = pd.Series(5.0, index=x.columns)
    release = x.index[7 * 144]
    # First observed peak appears only after release, so all first-day fits are silent.
    x.iloc[7 * 144 + 2, 0] = 50.0
    fits = threshold_schedule(
        x, scores, cutoffs, val_start=x.index[0], test_start=release
    )
    assert np.isinf(fits.loc[fits.date.eq(release), "threshold"]).all()
    with pytest.raises(ValueError, match="absent"):
        threshold_schedule(
            x,
            scores.drop(scores.index[7]),
            cutoffs,
            val_start=x.index[0],
            test_start=release,
        )
