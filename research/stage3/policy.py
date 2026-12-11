"""Hourly score thresholds and a shared false-alert budget for a ten-minute fleet."""

from collections import defaultdict

import numpy as np
import pandas as pd


HORIZON = 6
WINDOW = 72 * 6
SLOTS = 12
TARGET_RATE = 0.40
GAIN = 0.5


def replay(activity, scores, cutoffs, start, static_threshold, mode):
    """Replay from local midnight using the supplied earlier calibration observations.

    Return Boolean flags on the deployment time/cell grid and one schedule row
    per deployment hour. 'time' is when the decision threshold becomes known.
    'threshold' applies to that hour's six origin bins. 'tail' is the reference
    tail probability, and 'p0' is its calibration value. 'n_reference' counts
    cell-origins with a mature, observed negative outcome in the trailing 432
    mature bin positions. 'latest_ref_origin' is their latest actual bin start.
    'feedback_day', 'feedback_false' and 'feedback_grid_days' are populated only
    on the feedback controller's 01:00 review of the preceding deployment day.
    An exposure of zero is recorded and leaves the current tail unchanged.

    Thresholds are set before the hourly first bin is observed. Alerts are issued
    at the end of their bin and charged to its start date. The shared budget can
    use a settlement through the current observed bin before issuing another alert.
    """
    if mode not in ("fixed", "quantile", "feedback"):
        raise ValueError("expected fixed, quantile or feedback")
    if np.isnan(static_threshold):
        raise ValueError("missing static threshold")
    if not activity.index.equals(scores.index) or not activity.columns.equals(
        scores.columns
    ):
        raise ValueError("activity and score axes must match")
    index = activity.index
    step = pd.Timedelta(minutes=10)
    if (
        not isinstance(index, pd.DatetimeIndex)
        or not index.is_unique
        or not len(index)
        or index.hasnans
        or not activity.columns.is_unique
        or not ((index[1:] - index[:-1]) == step).all()
        or not index.equals(index.floor("10min"))
    ):
        raise ValueError("expected a ten-minute time/cell grid")
    start = pd.Timestamp(start)
    if index.tz is not None:
        start = (
            start.tz_localize(index.tz)
            if start.tz is None
            else start.tz_convert(index.tz)
        )
    if start != start.normalize() or start not in index:
        raise ValueError(
            "deployment must start at a local midnight present in the panel"
        )
    first = index.get_loc(start)
    cells = activity.columns.to_numpy(dtype=np.int64)
    x = activity.to_numpy(dtype=float)
    p = scores.to_numpy(dtype=float)
    level = cutoffs.reindex(activity.columns).to_numpy(dtype=float)
    if not np.isfinite(level).all() or not np.isfinite(p).all() or np.isinf(x).any():
        raise ValueError(
            "expected finite scores/cutoffs and finite or missing activity"
        )

    dates = index.normalize()
    observed = np.isfinite(x)
    low = observed & (x <= level)
    # Each entry starts False. It can first be populated at the end of bin j+6.
    negative = np.zeros(x.shape, dtype=bool)

    def settle(t):
        j = t - HORIZON
        after = slice(j + 1, t + 1)
        valid = low[j] & observed[after].all(axis=0)
        negative[j] = valid & low[after].all(axis=0)
        return valid

    for t in range(HORIZON, first):
        settle(t)
    calibration = p[:first][negative[:first]]
    p0 = float(
        np.clip(
            ((calibration >= static_threshold).sum() + 0.5) / (len(calibration) + 1),
            0.001,
            0.05,
        )
    )
    floor, ceiling = max(0.001, p0 / 4), min(0.05, 4 * p0)
    tail = p0
    issued = np.zeros(x.shape, dtype=bool)
    last = np.full(len(cells), first - HORIZON, dtype=int)
    used = defaultdict(int)
    false = defaultdict(int)
    exposed = defaultdict(lambda: np.zeros(len(cells), dtype=bool))
    schedule = []
    for i in range(first, len(index)):
        day = dates[i]
        if index[i].minute == 0:
            feedback_day, feedback_false, feedback_exposure = pd.NaT, None, None
            if mode == "feedback" and day > start and index[i].hour == 1:
                feedback_day = day - pd.DateOffset(days=1)
                feedback_false = false[feedback_day]
                feedback_exposure = int(exposed[feedback_day].sum())
                if feedback_exposure:
                    rate = feedback_false / feedback_exposure
                    adjustment = np.exp(GAIN * (TARGET_RATE - rate) / TARGET_RATE)
                    tail = float(np.clip(tail * adjustment, floor, ceiling))

            # At this hour boundary, bin i-1 is settled. Thus j=i-7 is mature.
            right = max(0, i - HORIZON)
            left = max(0, right - WINDOW)
            history = negative[left:right]
            n_reference = int(history.sum())
            latest = pd.NaT
            threshold = float(static_threshold)
            if n_reference:
                latest = index[left + np.flatnonzero(history.any(axis=1))[-1]]
                if mode != "fixed":
                    threshold = float(
                        np.quantile(p[left:right][history], 1 - tail, method="linear")
                    )
            schedule.append(
                dict(
                    time=index[i],
                    threshold=threshold,
                    tail=tail,
                    p0=p0,
                    n_reference=n_reference,
                    latest_ref_origin=latest,
                    feedback_day=feedback_day,
                    feedback_false=feedback_false,
                    feedback_grid_days=feedback_exposure,
                )
            )

        # Now the bin ending at index[i]+10min has arrived. Settlement precedes issuance.
        if i >= HORIZON:
            j = i - HORIZON
            valid = settle(i)
            if j >= first:
                charge_day = dates[j]
                booked = issued[j]
                exposed[charge_day] |= valid
                false[charge_day] += int((booked & negative[j]).sum())
                used[charge_day] -= int((booked & valid & ~negative[j]).sum())
        candidates = np.flatnonzero(
            low[i] & (p[i] >= threshold) & (i - last >= HORIZON)
        )
        if len(candidates):
            remaining = SLOTS - used[day]
            ranks = np.lexsort((cells[candidates], -p[i, candidates]))
            winners = candidates[ranks[:remaining]]
            issued[i, winners] = True
            last[winners] = i
            used[day] += len(winners)
            if not 0 <= used[day] <= SLOTS:
                raise RuntimeError("daily budget invariant failed")
    flags = pd.DataFrame(issued[first:], index=index[first:], columns=activity.columns)
    return flags, pd.DataFrame(schedule)
