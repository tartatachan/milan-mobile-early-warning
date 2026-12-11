"""Fixed and midnight-recalibrated warning thresholds for ≥20-minute early hits.

A forecast observes an entire ten-minute bin. A high bin three positions ahead
therefore begins twenty minutes after the forecast is issued. Both policies
start service on the first test day with no outstanding warning. Their shared
per-cell cooldown then runs continuously across all test midnights.
"""

import numpy as np
import pandas as pd

from evaluation import (
    BIN_MINUTES,
    _check_scores,
    _grid_exposure,
    evaluate,
    make_targets,
)


QUANTILES = np.linspace(0.0, 1.0, 101)
HORIZON = 6
LOOKBACK_DAYS = 7
EARLY_MINUTES = 20
FIXED_BUDGET = 0.50
ADAPTIVE_BUDGET = 0.35


def fit_threshold(scores, targets, budget):
    """Optimize early hits; ties go to fewer false alerts, then higher cutoff.

    Candidate cutoffs consist of 101 empirical percentiles of scores at
    evaluable validation origins (deduplicated), and an always-silent policy.
    Censored alerts consume cooldown. A real hit arriving too late to earn
    early-warning credit still counts as a true alert in the false-alert budget.
    """
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("invalid false-alert budget per grid-day")
    values = _check_scores(scores, targets)
    live = targets.at_risk & np.isfinite(values)
    valid = live & targets.labels.notna().to_numpy()
    if not valid.any():
        return np.inf
    dates, day_ids = np.unique(scores.index.normalize(), return_inverse=True)
    exposure = _grid_exposure(valid, day_ids, len(dates)).sum()
    cutoffs = np.unique(np.quantile(values[valid], QUANTILES))
    lag_to_start = targets.next_onset - np.arange(len(values))[:, None] - 1
    early = lag_to_start * BIN_MINUTES >= EARLY_MINUTES
    negative = valid & (targets.next_onset < 0)
    # Solve all candidate schedules simultaneously. A cell re-arms exactly
    # H bins after its last alarm. Their future windows are disjoint, so each
    # eligible onset at a given cell can earn early-warning credit only once.
    last = np.full((values.shape[1], len(cutoffs)), -targets.horizon, dtype=int)
    hits = np.zeros(len(cutoffs), dtype=int)
    false = np.zeros_like(hits)
    for pos in np.flatnonzero(live.any(axis=1)):
        issue = (
            live[pos, :, None]
            & (values[pos, :, None] >= cutoffs)
            & (pos - last >= targets.horizon)
        )
        last[issue] = pos
        hits += (issue & early[pos, :, None]).sum(axis=0)
        false += (issue & negative[pos, :, None]).sum(axis=0)
    best = (0, 0, np.inf)
    for i in np.flatnonzero(false <= budget * exposure):
        best = max(best, (int(hits[i]), -int(false[i]), float(cutoffs[i])))
    return best[2]


def _midnight(value, tz):
    t = pd.Timestamp(value)
    if tz is None:
        if t.tz is not None:
            raise ValueError("use local naive boundaries for a naive input clock")
    elif t.tz is None:
        t = t.tz_localize(tz)
    else:
        t = t.tz_convert(tz)
    if t != t.normalize():
        raise ValueError("split boundary must be local midnight")
    return t


def threshold_schedule(
    activity, scores, cutoffs, *, val_start, test_start, test_end=None
):
    """Build both daily schedules using frozen model scores and historical assays.

    Timestamps label bin starts. At midnight the 23:50 bin is complete. The
    22:50 origin is the last origin whose entire six-bin outcome is known.
    The seven-day recalibration window can cross the validation/test boundary.
    Each candidate replay on its historical fitting window starts at rest.
    """
    if (
        not isinstance(scores.index, pd.DatetimeIndex)
        or not scores.index.is_monotonic_increasing
    ):
        raise ValueError("expected increasing timestamp-indexed scores")
    if not scores.index.is_unique or not activity.index.is_unique:
        raise ValueError("duplicate timestamps")
    if not scores.columns.equals(activity.columns):
        raise ValueError("different target cells or cell ordering")
    tz = scores.index.tz
    start, release = _midnight(val_start, tz), _midnight(test_start, tz)
    end = _midnight(
        test_end
        if test_end is not None
        else scores.index[-1] + pd.Timedelta(minutes=BIN_MINUTES),
        tz,
    )
    if release - pd.DateOffset(days=LOOKBACK_DAYS) < start or end <= release:
        raise ValueError(
            "need seven complete validation days and a nonempty test interval"
        )

    grid = pd.date_range(start, end, inclusive="left", freq=f"{BIN_MINUTES}min")
    if not grid.isin(scores.index).all() or not grid.isin(activity.index).all():
        raise ValueError(
            "a ten-minute bin is absent; represent unavailable inputs as NaN"
        )

    def threshold(left, right, budget):
        span = grid[(grid >= left) & (grid < right)]
        targets = make_targets(activity.loc[span], cutoffs, horizon=HORIZON)
        return fit_threshold(scores.loc[span], targets, budget)

    fixed = threshold(start, release, FIXED_BUDGET)
    rows = []
    for day in pd.date_range(release, end, freq="D", inclusive="left"):
        back = day - pd.DateOffset(days=LOOKBACK_DAYS)
        adaptive = threshold(back, day, ADAPTIVE_BUDGET)
        for name, lo, hi, b, val in [
            ("fixed", start, release, FIXED_BUDGET, fixed),
            ("adaptive", back, day, ADAPTIVE_BUDGET, adaptive),
        ]:
            rows.append(
                dict(
                    date=day,
                    policy=name,
                    threshold=val,
                    fit_start=lo,
                    fit_end_exclusive=hi,
                    budget=b,
                )
            )
    return pd.DataFrame(rows)


def apply_schedule(scores, targets, schedule_one_policy):
    """Apply the per-day cutoffs, then run ONE chronological event evaluation."""
    if schedule_one_policy.empty or schedule_one_policy["policy"].nunique() != 1:
        raise ValueError("provide thresholds for a single policy")
    by_day = schedule_one_policy.set_index("date")["threshold"]
    if not by_day.index.is_unique:
        raise ValueError("multiple cutoffs for one day")
    thresholds = by_day.reindex(scores.index.normalize()).to_numpy()
    if np.isnan(thresholds).any():
        raise ValueError("every scoring day needs a cutoff")
    values = _check_scores(scores, targets)
    triggers = np.where(
        np.isfinite(values), (values >= thresholds[:, None]).astype(float), np.nan
    )
    probs = pd.DataFrame(triggers, index=scores.index, columns=scores.columns)
    return evaluate(probs, targets, 0.5)


def run_policies(activity, scores, cutoffs, *, val_start, test_start, test_end=None):
    """Return summary, day-level counts, and daily threshold audit as DataFrames."""
    schedule = threshold_schedule(
        activity,
        scores,
        cutoffs,
        val_start=val_start,
        test_start=test_start,
        test_end=test_end,
    )
    test_days = schedule["date"].unique()
    selected = scores.index.normalize().isin(test_days)
    test = scores.loc[selected]
    actual = make_targets(activity.loc[test.index], cutoffs, horizon=HORIZON)
    records, by_day = [], []
    for name, group in schedule.groupby("policy", sort=False):
        summary, daily = apply_schedule(test, actual, group)
        records.append(dict(policy=name, **summary))
        by_day.append(daily.assign(policy=name).reset_index())
    return pd.DataFrame(records), pd.concat(by_day, ignore_index=True), schedule
