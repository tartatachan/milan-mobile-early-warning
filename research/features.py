"""Causal, ten-minute activity features on the original 100 × 100 Milan grid."""

import numpy as np
import pandas as pd


def coordinates(cell):
    """Grid identifier 1 is the first square of the first row."""
    return divmod(int(cell) - 1, 100)


def manhattan(a, b):
    ay, ax = coordinates(a)
    by, bx = coordinates(b)
    return abs(ay - by) + abs(ax - bx)


def choose_peers(means, targets, min_far_distance):
    """Pair each observed adjacent square to a unique, activity-matched distant square."""
    means = means.loc[np.isfinite(means) & means.gt(0)]
    log_activity = np.log1p(means)
    cells = sorted(means.index)
    pairs = []
    if min_far_distance < 2:
        raise ValueError("Distant controls must exclude first-order neighbors")
    for target in targets:
        if target not in means:
            raise ValueError(f"Cell {target} has no positive training mean")
        neighbors = [c for c in cells if manhattan(target, c) == 1]
        candidates = {c for c in cells if manhattan(target, c) >= min_far_distance}
        if not neighbors or len(candidates) < len(neighbors):
            raise ValueError(
                f"Cell {target}: {len(neighbors)} neighbors, {len(candidates)} distant candidates"
            )
        for near in neighbors:
            # Numeric grid ID resolves exact ties. Reuse is allowed across different target cells.
            far = min(
                candidates, key=lambda c: (abs(log_activity[c] - log_activity[near]), c)
            )
            candidates.remove(far)
            pairs.append(
                dict(
                    cell=target,
                    neighbor=near,
                    distant=far,
                    distance=manhattan(target, far),
                    neighbor_train_mean=means[near],
                    distant_train_mean=means[far],
                )
            )
    return pd.DataFrame.from_records(pairs)


def clock(index):
    """Aware timestamps retain instant; a naive index is assumed to be local civil time."""
    return index.tz_convert("Europe/Rome") if index.tz is not None else index


def calendar_features(index):
    times = clock(index)
    minutes = times.hour * 60 + times.minute
    phase = minutes * (2 * np.pi / 1440)
    return pd.DataFrame(
        {
            "clock_sin": np.sin(phase),
            "clock_cos": np.cos(phase),
            "weekday": times.dayofweek,
        },
        index=index,
    )


def history(series, prefix):
    """Past and issued-bin log activity. NaN retains unavailable readings."""
    recent = series.rolling(6, min_periods=3)
    result = {
        "now": series,
        "ago10": series.shift(1),
        "ago30": series.shift(3),
        "ago60": series.shift(6),
        "change30": series.diff(3),
        "mean60": recent.mean(),
        "std60": recent.std(),
        "mean180": series.rolling(18, min_periods=9).mean(),
        "ago_day": series.shift(144),
        "ago_week": series.shift(1008),
    }
    return pd.DataFrame(result, index=series.index).add_prefix(prefix)


def build_features(panel, target_ids, train_end, min_far_distance=10):
    """Return a time/cell feature frame and peer mappings. train_end is exclusive."""
    if (
        not isinstance(panel.index, pd.DatetimeIndex)
        or not panel.index.is_monotonic_increasing
    ):
        raise ValueError("Expected a chronologically sorted DatetimeIndex")
    increments = panel.index[1:] - panel.index[:-1]
    if len(increments) == 0 or not (increments == pd.Timedelta(minutes=10)).all():
        raise ValueError(
            "Provide a complete ten-minute index, using NaN for missing observations"
        )
    if not panel.columns.is_unique or not all(
        isinstance(c, (int, np.integer)) and 1 <= c <= 10000 for c in panel
    ):
        raise ValueError(
            "Expected unique original integer grid identifiers 1 through 10000"
        )
    targets = list(target_ids)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Provide distinct target cells")
    means = panel.loc[panel.index < train_end].mean()
    peers = choose_peers(means, targets, min_far_distance)
    needed = sorted(set(targets) | set(peers.neighbor) | set(peers.distant))
    values = panel[needed]
    if (values < 0).any().any() or np.isinf(values.to_numpy()).any():
        raise ValueError("Negative or infinite internet activity")
    # A train-only per-cell center gives the pooled model comparable activity scales.
    centered = np.log1p(values) - np.log1p(means[needed])
    calendar = calendar_features(panel.index)
    batches = []
    for target, matches in peers.groupby("cell", sort=False):
        local = history(centered[target], "local_")
        local["local_log_mean_training"] = np.log1p(means[target])
        pieces = [calendar, local]
        for group in ["neighbor", "distant"]:
            peers_now = centered[matches[group].tolist()]
            visible = peers_now.notna().sum(axis=1)
            # Require a strict majority of peers before using the aggregated activity.
            avg = peers_now.mean(axis=1).where(visible > peers_now.shape[1] / 2)
            peer_history = history(avg, f"{group}_")
            peer_history[f"{group}_available_fraction"] = visible / peers_now.shape[1]
            pieces.append(peer_history)
        block = pd.concat(pieces, axis=1).astype("float32")
        block.index.name = "time"
        batches.append(block.assign(cell=int(target)).set_index("cell", append=True))
    return pd.concat(batches).sort_index(), peers
