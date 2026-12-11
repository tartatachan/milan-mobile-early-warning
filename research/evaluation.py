"""Event-level evaluation of early warnings on a ten-minute grid.

All inputs to a call describe one chronological split. The final six origins
are right-censored for a six-bin horizon. Censoring affects scoring only:
an issued but unscorable alert still consumes its cooldown.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


BIN_MINUTES = 10
THRESHOLD_QUANTILES = np.linspace(0, 1, 201)


@dataclass
class Targets:
    labels: pd.DataFrame
    at_risk: np.ndarray
    observed_onsets: np.ndarray
    next_onset: np.ndarray
    horizon: int


def make_targets(activity, cutoffs, horizon=6):
    """Label each low-current origin by a strictly future onset in (t,t+h]."""
    if not isinstance(activity.index, pd.DatetimeIndex) or activity.index.hasnans:
        raise ValueError("expected a DatetimeIndex without missing times")
    if not activity.columns.is_unique or not cutoffs.index.is_unique:
        raise ValueError("duplicate grid identifiers")
    if (
        horizon < 1
        or not isinstance(horizon, (int, np.integer))
        or len(activity) <= horizon
    ):
        raise ValueError("horizon must cover at least one bin and fit in the split")
    if not (
        activity.index.to_series().diff().iloc[1:] == pd.Timedelta(minutes=BIN_MINUTES)
    ).all():
        raise ValueError(
            "reindex to consecutive 10-minute bins, preserving gaps as missing"
        )
    if not activity.columns.isin(cutoffs.index).all():
        raise ValueError("missing training cutoff for target grid")
    x = activity.to_numpy(dtype=float, na_value=np.nan)
    cut = cutoffs.reindex(activity.columns).to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(x) & np.isfinite(cut)[None, :]
    high = valid & (x > cut)
    at_risk = valid & ~high
    onset = np.zeros_like(high)
    onset[1:] = high[1:] & at_risk[:-1]
    next_onset = np.full(x.shape, -1, dtype=np.int32)
    complete = at_risk.copy()
    # Iterate backwards so a nearer onset replaces a farther one.
    for lag in range(horizon, 0, -1):
        complete[:-lag] &= valid[lag:]
        next_onset[:-lag] = np.where(
            onset[lag:], np.arange(lag, len(x))[:, None], next_onset[:-lag]
        )
    complete[-horizon:] = False
    next_onset[~complete] = -1
    labels = pd.DataFrame(
        np.where(complete, (next_onset >= 0).astype(float), np.nan),
        index=activity.index,
        columns=activity.columns,
    )
    return Targets(labels, at_risk, onset, next_onset, horizon)


def _check_scores(scores, targets):
    if not scores.index.equals(targets.labels.index) or not scores.columns.equals(
        targets.labels.columns
    ):
        raise ValueError("score and target time/grid axes must match exactly")
    values = scores.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("scores must be finite or missing")
    return values


def _grid_exposure(valid, day_codes, days):
    # A grid-day counts once if it contains any evaluable decision.
    out = np.zeros((days, valid.shape[1]), dtype=bool)
    np.logical_or.at(out, day_codes, valid)
    return out.sum(axis=1)


def _alarm_rows(scores, eligible, threshold, horizon):
    """Produce time indices and grid indices; an alert can re-arm at t+h."""
    last = np.full(scores.shape[1], -horizon, dtype=int)
    issue = eligible & (scores >= threshold)
    t_out, cells_out = [], []
    for t in np.flatnonzero(issue.any(axis=1)):
        cells = np.flatnonzero(issue[t] & (t - last >= horizon))
        if len(cells):
            t_out.append(np.full(len(cells), t, dtype=int))
            cells_out.append(cells)
            last[cells] = t
    if not t_out:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    return np.concatenate(t_out), np.concatenate(cells_out)


def choose_threshold(scores, targets, budget=0.5):
    """On validation, maximize unique hits, then minimize false alerts, then maximize cutoff."""
    if not np.isfinite(budget) or budget < 0:
        raise ValueError(
            "expected nonnegative false-alert budget per evaluable grid-day"
        )
    values = _check_scores(scores, targets)
    live = targets.at_risk & np.isfinite(values)
    valid = live & targets.labels.notna().to_numpy()
    if not valid.any():
        raise ValueError("no scorable validation origins")
    days, codes = np.unique(scores.index.normalize(), return_inverse=True)
    exposure = _grid_exposure(valid, codes, len(days)).sum()
    thresholds = np.unique(np.quantile(values[valid], THRESHOLD_QUANTILES))
    positive = targets.next_onset >= 0
    # Vectorize over small batches of thresholds to bound scratch space.
    best = (0, 0, np.inf)
    n_cells = values.shape[1]
    for group in np.array_split(thresholds, (len(thresholds) + 31) // 32):
        last = np.full((n_cells, len(group)), -targets.horizon, dtype=np.int32)
        hits = np.zeros(len(group), dtype=np.int64)
        false = np.zeros_like(hits)
        for t in np.flatnonzero(live.any(axis=1)):
            issue = (
                live[t, :, None]
                & (values[t, :, None] >= group)
                & (t - last >= targets.horizon)
            )
            last[issue] = t
            # Equal-width disjoint warning windows guarantee at most one hit per onset and cell.
            hits += (issue & positive[t, :, None]).sum(axis=0)
            false += (issue & (valid[t] & ~positive[t])[:, None]).sum(axis=0)
        for i, threshold in enumerate(group):
            if false[i] <= budget * exposure:
                best = max(best, (int(hits[i]), -int(false[i]), float(threshold)))
    return best[2]


def evaluate(scores, targets, threshold):
    """Return summary and calendar-day counts suitable for paired resampling.

    Event denominator counts observed onsets reachable as the FIRST onset
    from at least one scorable origin. Hits and denominators belong to the
    onset day. False alerts and grid-day exposure belong to the issue day.
    """
    values = _check_scores(scores, targets)
    if np.isnan(threshold):
        raise ValueError("invalid alert threshold")
    live = targets.at_risk & np.isfinite(values)
    valid = live & targets.labels.notna().to_numpy()
    if not valid.any():
        raise ValueError("no scorable forecast origins")
    n, n_cells = values.shape
    index = scores.index
    unique_days, day_codes = np.unique(index.normalize(), return_inverse=True)
    n_days = len(unique_days)
    exposure = _grid_exposure(valid, day_codes, n_days)
    candidate_t, candidate_cells = np.where(valid & (targets.next_onset >= 0))
    event_keys = np.unique(
        targets.next_onset[candidate_t, candidate_cells].astype(np.int64) * n_cells
        + candidate_cells
    )
    issued, cells = _alarm_rows(values, live, threshold, targets.horizon)
    scorable = valid[issued, cells]
    matched = targets.next_onset[issued, cells]
    hit = matched >= 0
    lead = (matched[hit] - issued[hit]) * BIN_MINUTES
    # The current bin is available at its end. The first high bin starts
    # one full interval before its own activity can be confirmed.
    lead_to_start = lead - BIN_MINUTES
    hit_keys = matched[hit].astype(np.int64) * n_cells + cells[hit]
    if len(hit_keys) != len(np.unique(hit_keys)):
        raise AssertionError("more than one hit for the same grid onset")

    def count(times):
        return np.bincount(day_codes[times], minlength=n_days)

    daily = pd.DataFrame(
        {
            "observed_onsets": count(np.nonzero(targets.observed_onsets)[0]),
            "events": count(event_keys // n_cells),
            "hits": count(matched[hit]),
            "hits_at_least_10min_before_start": count(
                matched[hit][lead_to_start >= 10]
            ),
            "hits_at_least_20min_before_start": count(
                matched[hit][lead_to_start >= 20]
            ),
            "false_alerts": count(issued[scorable & ~hit]),
            "alerts_issued": count(issued),
            "unscorable_alerts": count(issued[~scorable]),
            "grid_days": exposure,
            "evaluable_origins": np.bincount(
                day_codes, weights=valid.sum(axis=1), minlength=n_days
            ).astype(int),
        },
        index=pd.DatetimeIndex(unique_days, name="date"),
    )
    totals = {k: int(v) for k, v in daily.sum().items()}
    n_events, detected = totals["events"], totals["hits"]
    metrics = {
        **totals,
        "missed_events": n_events - detected,
        "event_recall": detected / n_events if n_events else np.nan,
        "false_alerts_per_grid_day": totals["false_alerts"] / totals["grid_days"],
        "median_lead_minutes": float(np.median(lead)) if len(lead) else np.nan,
        "median_lead_to_onset_start_minutes": float(np.median(lead_to_start))
        if len(lead)
        else np.nan,
        "recall_at_least_20min_before_start": totals["hits_at_least_20min_before_start"]
        / n_events
        if n_events
        else np.nan,
        "evaluable_grid_hours": totals["evaluable_origins"] * BIN_MINUTES / 60,
    }
    return metrics, daily


def paired_bootstrap(daily_a, daily_b, seed=20261210, n_boot=4000, block_days=2):
    """A minus B: resample whole days with all cells, circular blocks of 2 days."""
    if not daily_a.index.equals(daily_b.index):
        raise ValueError("dates must match for a paired comparison")
    for key in ["events", "grid_days", "evaluable_origins"]:
        if not daily_a[key].equals(daily_b[key]):
            raise ValueError(f"common scoring population required: {key}")
    n = len(daily_a)
    if n < block_days or block_days < 1 or n_boot < 1:
        raise ValueError("insufficient days for the requested blocks")
    if not (
        np.diff(daily_a.index.tz_localize(None).normalize().values).astype(
            "timedelta64[D]"
        )
        == np.timedelta64(1, "D")
    ).all():
        raise ValueError("expected consecutive dates")
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(n_boot, (n + block_days - 1) // block_days, 1))
    draws = ((starts + np.arange(block_days)) % n).reshape(n_boot, -1)[:, :n]
    result = {"days": n, "block_days": block_days, "n_boot": n_boot, "seed": seed}
    for metric, numerator, denominator in [
        ("recall", "hits", "events"),
        ("false_alerts_per_grid_day", "false_alerts", "grid_days"),
    ]:
        delta = (daily_a[numerator] - daily_b[numerator]).to_numpy()
        base = daily_a[denominator].to_numpy()
        b = base[draws].sum(axis=1)
        if (b > 0).any():
            samples = delta[draws].sum(axis=1)[b > 0] / b[b > 0]
            low, high = np.quantile(samples, [0.025, 0.975])
        else:
            low = high = np.nan
        result.update(
            {
                f"delta_{metric}": delta.sum() / base.sum() if base.sum() else np.nan,
                f"{metric}_lo95": float(low),
                f"{metric}_hi95": float(high),
            }
        )
    return result
