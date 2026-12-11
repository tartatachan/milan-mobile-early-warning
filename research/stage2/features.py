"""Causal local and spatial features for the Milan ten-minute activity panel.

Rows are indexed by the original bin timestamp t and are issued once bin t has
closed. Per-cell log centres, queen-neighbour controls and their matching inputs
use November 1-16, 2013 (Europe/Rome) exclusively. The sampled-area background
excludes the target and the union of both peer groups. Peer history is available
through t-1; now_near_/now_far_ use the newly closed bin t.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ZONE = "Europe/Rome"
START = pd.Timestamp("2013-11-01", tz=ZONE)
STOP = pd.Timestamp("2013-11-17", tz=ZONE)
PER_DAY = 144
STEP = pd.Timedelta(minutes=10)
SCALE_FLOOR = 0.05


def training_block(log_panel):
    civil = log_panel.index.tz_convert(ZONE)
    mask = (civil >= START) & (civil < STOP)
    train = log_panel.loc[mask]
    expected = pd.date_range(START, STOP, freq=STEP, inclusive="left")
    if not train.index.tz_convert(ZONE).equals(expected):
        raise ValueError(
            "Required complete November 1–16 time axis, with missing values marked NaN"
        )
    if (train.notna().mean() < 0.90).any():
        raise ValueError("Some cells lack 90% training coverage")
    return train


def match_peers(train, targets):
    """Assign a unique activity-matched far control to each observed queen neighbour."""
    ids = train.columns.to_numpy()
    row, col = np.divmod(ids - 1, 100)
    means = train.mean().to_numpy()
    scales = train.std(ddof=0).to_numpy()
    moments = np.column_stack((means, scales))
    moment_sd = moments.std(axis=0)
    # Each cost component is dimensionless. The hourly profile is standardized
    # within each cell so shape adds information beyond mean and variation.
    standardized = (moments - moments.mean(axis=0)) / np.maximum(moment_sd, 1e-12)
    hourly = train.groupby(train.index.tz_convert(ZONE).hour).mean().to_numpy().T
    shape = (hourly - hourly.mean(axis=1, keepdims=True)) / np.maximum(
        hourly.std(axis=1, keepdims=True), SCALE_FLOOR
    )
    assignments = []
    for target in targets:
        target_row, target_col = divmod(target - 1, 100)
        dy, dx = np.abs(row - target_row), np.abs(col - target_col)
        near = np.flatnonzero(np.maximum(dy, dx) == 1)
        far = np.flatnonzero(dy + dx >= 10)
        if len(near) == 0 or len(far) < len(near):
            raise ValueError(f"Insufficient nearby or distant cells for {target}")
        mz = standardized[near, None, :] - standardized[far, :]
        profile_mse = np.square(shape[near, None, :] - shape[far, :]).mean(axis=2)
        cost = np.square(mz).sum(axis=2) + profile_mse
        near_indices, far_indices = linear_sum_assignment(cost)
        for i, j in zip(near_indices, far_indices):
            a, b = near[i], far[j]
            assignments.append(
                dict(
                    cell=target,
                    neighbor=int(ids[a]),
                    distant=int(ids[b]),
                    near_manhattan=int(dy[a] + dx[a]),
                    far_manhattan=int(dy[b] + dx[b]),
                    near_train_log_mean=means[a],
                    far_train_log_mean=means[b],
                    near_train_log_sd=scales[a],
                    far_train_log_sd=scales[b],
                    abs_z_mean_gap=abs(mz[i, j, 0]),
                    abs_z_sd_gap=abs(mz[i, j, 1]),
                    hourly_shape_rmse=np.sqrt(profile_mse[i, j]),
                    matching_cost=cost[i, j],
                    candidate_count=len(far),
                    all_candidate_median_cost=np.median(cost[i]),
                    all_candidate_median_abs_z_mean_gap=np.median(abs(mz[i, :, 0])),
                    all_candidate_median_abs_z_sd_gap=np.median(abs(mz[i, :, 1])),
                    all_candidate_median_shape_rmse=np.median(np.sqrt(profile_mse[i])),
                )
            )
    return pd.DataFrame(assignments)


def local_features(x, mean_log):
    civil = x.index.tz_convert(ZONE)
    phase = (civil.hour * 60 + civil.minute) * (2 * np.pi / 1440.0)
    window = x.rolling(6, min_periods=3)
    return pd.DataFrame(
        dict(
            level=x,
            lag1=x.shift(1),
            lag3=x.shift(3),
            lag6=x.shift(6),
            lag144=x.shift(144),
            lag1008=x.shift(1008),
            mean6=window.mean(),
            sd6=window.std(),
            mean18=x.rolling(18, min_periods=9).mean(),
            delta3=x.diff(3),
            train_mean_log=mean_log,
            clock_sin=np.sin(phase),
            clock_cos=np.cos(phase),
            weekday=civil.dayofweek,
        ),
        index=x.index,
    ).add_prefix("local_")


def residual_features(x):
    """Compare current centered log activity to the same slot on the preceding seven days."""
    civil = x.index.tz_convert(ZONE)
    # Lookup by local civil timestamp rather than assuming that every day has 144 UTC bins.
    stamps = civil.tz_localize(None)
    if stamps.has_duplicates:
        raise ValueError(
            "Ambiguous local daylight-saving slots outside the study interval"
        )
    by_civil = pd.Series(x.to_numpy(), index=stamps)
    history = np.column_stack(
        [
            by_civil.reindex(stamps - pd.Timedelta(days=d)).to_numpy()
            for d in range(1, 8)
        ]
    )
    hist = pd.DataFrame(history, index=x.index)
    valid = (hist.count(axis=1) >= 4) & (
        stamps.normalize() >= stamps[0].normalize() + pd.Timedelta(days=7)
    )
    center = hist.mean(axis=1).where(valid)
    sd = hist.std(axis=1).where(valid)
    residual = x - center
    z = residual / sd.clip(lower=SCALE_FLOOR)
    return pd.DataFrame(
        dict(
            slot_mean7d=center,
            slot_sd7d=sd,
            delta=residual,
            z=z,
            delta_lag1=residual.shift(1),
            z_lag1=z.shift(1),
        )
    ).add_prefix("residual_")


def spatial_features(group, target):
    """Identical reducers for adjacent and distant peers, returning lagged and current features."""
    coverage = group.notna().mean(axis=1)
    valid = coverage > 0.5
    level = group.mean(axis=1).where(valid)
    spread = group.std(axis=1, ddof=0).where(valid)
    lag1, lag3 = level.shift(1), level.shift(3)
    past = lag1.rolling(6, min_periods=3)
    history = pd.DataFrame(
        dict(
            level_lag1=lag1,
            level_lag3=lag3,
            level_lag6=level.shift(6),
            delta_lag1_3=lag1 - lag3,
            mean6_lag1=past.mean(),
            sd6_lag1=past.std(),
            spread_lag1=spread.shift(1),
            gradient_lag1=lag1 - target.shift(1),
            coverage_lag1=coverage.shift(1),
        )
    )
    now = pd.DataFrame(
        dict(
            level=level,
            delta=level - lag1,
            spread=spread,
            gradient=level - target,
            coverage=coverage,
        )
    )
    return history, now


def background_features(group):
    coverage = group.notna().mean(axis=1)
    level = group.mean(axis=1).where(coverage > 0.5)
    lag1, lag3 = level.shift(1), level.shift(3)
    past = lag1.rolling(6, min_periods=3)
    return pd.DataFrame(
        dict(
            level_lag1=lag1,
            level_lag3=lag3,
            level_lag6=level.shift(6),
            delta_lag1_3=lag1 - lag3,
            mean6_lag1=past.mean(),
            sd6_lag1=past.std(),
            coverage_lag1=coverage.shift(1),
            level=level,
            delta=level - lag1,
        )
    ).add_prefix("macro_")


def build(panel, target_ids):
    """Return float32 features at (time, cell), plus one row per matched control pair.

    Local activity, peer levels and the background are log1p(activity) minus that
    cell's November training mean log1p(activity). Group levels are unweighted
    means of finite members and require a strict majority. Spread is the population
    standard deviation across those members; gradient is group level minus local
    level at the same timestamp. The common macro includes both t and past values.
    """
    if not isinstance(panel.index, pd.DatetimeIndex) or panel.index.tz is None:
        raise ValueError("Use timezone-aware ten-minute bin timestamps")
    if panel.empty or not np.all(np.diff(panel.index.asi8) == STEP.value):
        raise ValueError(
            "Provide consecutive ten-minute bins; represent missing activity with NaN"
        )
    raw = panel.rename(columns=int).sort_index(axis=1)
    if not raw.columns.is_unique or min(raw.columns) < 1 or max(raw.columns) > 10000:
        raise ValueError("Expected unique original Milan grid identifiers")
    arr = raw.to_numpy(dtype=float)
    if np.isinf(arr).any() or (arr < 0).any():
        raise ValueError(
            "Original activity must be nonnegative and finite where observed"
        )
    targets = [int(c) for c in target_ids]
    if (
        not targets
        or len(set(targets)) != len(targets)
        or not set(targets).issubset(raw.columns)
    ):
        raise ValueError("Expected distinct observed target cells")
    logs = np.log1p(raw)
    train = training_block(logs)
    centres = train.mean()
    centered = logs - centres
    matching = match_peers(train, targets)
    batches = []
    for cell, peers in matching.groupby("cell", sort=False):
        x = centered[cell]
        near_ids, far_ids = peers.neighbor.tolist(), peers.distant.tolist()
        near_past, near_now = spatial_features(centered[near_ids], x)
        far_past, far_now = spatial_features(centered[far_ids], x)
        background = centered.drop(columns=[cell, *near_ids, *far_ids])
        parts = [
            local_features(x, centres[cell]),
            residual_features(x),
            background_features(background),
            near_past.add_prefix("near_"),
            far_past.add_prefix("far_"),
            near_now.add_prefix("now_near_"),
            far_now.add_prefix("now_far_"),
        ]
        frame = pd.concat(parts, axis=1).astype("float32")
        batches.append(
            frame.rename_axis("time").assign(cell=cell).set_index("cell", append=True)
        )
    return pd.concat(batches).sort_index(), matching
