"""Real-time reservation of a daily false-alert allowance for a fixed fleet."""

from collections import defaultdict

import numpy as np
import pandas as pd


def issue_alerts(
    activity, scores, cutoffs, threshold_by_day, *, daily_slots=None, horizon=6
):
    """Use only observations through the current bin. Return a binary issue mask."""
    if not activity.index.equals(scores.index) or not activity.columns.equals(
        scores.columns
    ):
        raise ValueError("Unaligned observations and predictions")
    if not activity.index.is_monotonic_increasing or not activity.index.is_unique:
        raise ValueError("Unordered decision clock")
    if (
        len(activity) < 2
        or not (np.diff(activity.index.asi8) == pd.Timedelta(minutes=10).value).all()
    ):
        raise ValueError("Expected consecutive ten-minute bins")
    if daily_slots is not None and (
        not isinstance(daily_slots, int) or daily_slots < 0
    ):
        raise ValueError("Invalid daily quota")
    days = activity.index.normalize()
    thresholds = threshold_by_day.reindex(days).to_numpy()
    if np.isnan(thresholds).any():
        raise ValueError("Missing daily threshold")
    values, probabilities = activity.to_numpy(), scores.to_numpy()
    cell_ids = activity.columns.to_numpy()
    levels = cutoffs.reindex(activity.columns).to_numpy()
    if not np.isfinite(levels).all() or not np.isfinite(probabilities).all():
        raise ValueError("Missing cutoff or model score")
    issued = np.zeros(values.shape, dtype=bool)
    last = np.full(len(cell_ids), -horizon, dtype=int)
    used = defaultdict(int)
    for t, day in enumerate(days):
        if daily_slots is not None and t >= horizon:
            past = t - horizon
            booked = np.flatnonzero(issued[past])
            if booked.size:
                observed = values[past + 1 : t + 1, booked]
                confirmed = np.isfinite(observed).all(axis=0) & (
                    observed > levels[booked]
                ).any(axis=0)
                used[days[past]] -= int(confirmed.sum())
        eligible = (
            (t - last >= horizon)
            & np.isfinite(values[t])
            & (values[t] <= levels)
            & (probabilities[t] >= thresholds[t])
        )
        candidates = np.flatnonzero(eligible)
        if daily_slots is not None and candidates.size:
            capacity = daily_slots - used[day]
            rank = np.lexsort((cell_ids[candidates], -probabilities[t, candidates]))
            candidates = candidates[rank[:capacity]]
            used[day] += len(candidates)
            if not 0 <= used[day] <= daily_slots:
                raise AssertionError("Daily allowance invariant failed")
        issued[t, candidates] = True
        last[candidates] = t
    return pd.DataFrame(issued, index=activity.index, columns=activity.columns)


def scored_ledger(issued, scores, targets):
    """Annotate decisions after issuance, for independent replay and inspection."""
    times, cols = np.where(issued.to_numpy())
    future = targets.next_onset[times, cols]
    valid = targets.labels.notna().to_numpy()[times, cols]
    frame = pd.DataFrame(
        {
            "bin_start": issued.index[times],
            "issued_at": issued.index[times] + pd.Timedelta(minutes=10),
            "cell": issued.columns.to_numpy()[cols],
            "score": scores.to_numpy()[times, cols],
            "outcome": np.where(
                future >= 0, "hit", np.where(valid, "false", "censored")
            ),
            "lead_minutes": np.where(future >= 0, (future - times - 1) * 10, np.nan),
        }
    )
    matched = pd.Series(issued.index[np.maximum(future, 0)])
    frame["onset_at"] = matched.where(future >= 0)
    return frame
