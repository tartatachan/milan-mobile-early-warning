"""Streaming features for the Milan grid-cell hazard model.

A timestamp identifies the start of a completed ten-minute observation. The
output is available at the end of that bin. Raw values may be missing (NaN).
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


ZONE = ZoneInfo("Europe/Rome")
BINS_PER_DAY = 144
WEEK = 7 * BINS_PER_DAY
FEATURE_NAMES = (
    "local_level",
    "local_lag144",
    "local_lag1008",
    "local_train_mean_log",
    "local_clock_sin",
    "local_clock_cos",
    "local_weekday",
    "residual_slot_mean7d",
    "residual_slot_sd7d",
    "residual_delta",
    "residual_z",
    "macro_level",
    "macro_delta",
    "macro_level_lag1",
    "macro_sd6_lag1",
    "macro_coverage_lag1",
    "near_level_lag1",
    "near_sd6_lag1",
    "near_spread_lag1",
    "near_gradient_lag1",
    "near_coverage_lag1",
)


def column_stats(rows, *, minimum, ddof):
    """Finite mean and standard deviation over history rows, separately by column."""
    valid = np.isfinite(rows)
    count = valid.sum(axis=0)
    mean = np.nansum(rows, axis=0) / np.maximum(count, 1)
    deviations = np.where(valid, rows - mean, 0.0)
    sd = np.sqrt(np.square(deviations).sum(axis=0) / np.maximum(count - ddof, 1))
    return np.where(count >= minimum, mean, np.nan), np.where(count >= minimum, sd, np.nan)


class StreamFeatures:
    """Compute 21 features per target. Supply raw activity in source_ids order."""

    def __init__(self, source_ids, cells, log_centres, matching):
        self.source_ids = np.array(source_ids, dtype=np.int64)
        self.cells = np.array(cells, dtype=np.int64)
        self.centres = np.array(log_centres, dtype=np.float64)
        if (
            self.source_ids.ndim != 1
            or self.cells.ndim != 1
            or not len(self.cells)
            or len(set(self.source_ids)) != len(self.source_ids)
            or len(set(self.cells)) != len(self.cells)
            or self.centres.shape != self.source_ids.shape
            or not np.isfinite(self.centres).all()
        ):
            raise ValueError("invalid source IDs, target IDs or frozen log centres")
        positions = {cell: i for i, cell in enumerate(self.source_ids)}
        self.target_idx = np.array([positions[cell] for cell in self.cells])
        near = np.zeros((len(self.cells), len(self.source_ids)), dtype=bool)
        far = np.zeros_like(near)
        target_row = {cell: i for i, cell in enumerate(self.cells)}
        for target, neighbor, distant in matching:
            row = target_row[int(target)]
            near[row, positions[int(neighbor)]] = True
            far[row, positions[int(distant)]] = True
        macro = ~(near | far)
        macro[np.arange(len(self.cells)), self.target_idx] = False
        if not near.any(axis=1).all() or not macro.any(axis=1).all():
            raise ValueError("each target requires adjacent peers and a background group")
        self.near, self.macro = near, macro
        self.near_n, self.macro_n = near.sum(axis=1), macro.sum(axis=1)
        n = len(self.cells)
        self.local = np.full((WEEK, n), np.nan)
        # Calendar slots are distinct from fixed UTC lags when the offset changes.
        # Eight civil dates suffice even for a 25-hour day.
        self.civil_slots = {}
        self.first_ordinal = None
        self.near_levels = np.full((6, n), np.nan)
        self.macro_levels = np.full((6, n), np.nan)
        self.prev_near_spread = np.full(n, np.nan)
        self.prev_near_cov = np.full(n, np.nan)
        self.prev_macro_cov = np.full(n, np.nan)
        self.step = 0
        self.last_time = None

    @classmethod
    def from_research(cls, research_dir):
        """Load only November 1–16 for centres and the existing peer assignments."""
        import pandas as pd

        root = Path(research_dir)
        warm = pd.read_csv(root / "data/activity.csv.gz", index_col=0, nrows=16 * BINS_PER_DAY)
        times = pd.to_datetime(warm.index, utc=True).tz_convert(ZONE)
        expected = pd.date_range(
            "2013-11-01", "2013-11-17", freq="10min", inclusive="left", tz=ZONE
        )
        if not times.equals(expected):
            raise ValueError("warm-up clock must cover the first sixteen days of November")
        warm.columns = warm.columns.astype(int)
        warm = warm.sort_index(axis=1)
        centres = np.log1p(warm).mean().to_numpy()
        cells = pd.read_csv(root / "results/event_thresholds.csv").cell.to_numpy()
        matching = pd.read_csv(root / "stage2/results/peer_matching.csv")
        return cls(
            warm.columns, cells, centres, matching[["cell", "neighbor", "distant"]].to_numpy()
        )

    @staticmethod
    def group(centered, observed, membership, total):
        """Pool the observed cells only when a strict majority of a group reported."""
        count = (membership & observed).sum(axis=1)
        v = np.where(membership & observed, centered, 0.0)
        means = v.sum(axis=1) / np.maximum(count, 1)
        coverage = count / total
        return np.where(coverage > 0.5, means, np.nan), coverage, count

    def _weekly_baseline(self, ordinal, slot):
        previous = np.full((7, len(self.cells)), np.nan)
        for days_back in range(1, 8):
            row = self.civil_slots.get(ordinal - days_back, {}).get(slot)
            if row is not None:
                previous[days_back - 1] = row
        centre, spread = column_stats(previous, minimum=4, ddof=1)
        if ordinal - self.first_ordinal < 7:
            centre.fill(np.nan)
            spread.fill(np.nan)
        return centre, spread

    def push(self, utc_seconds, raw):
        """Compute one [target, feature] array after a ten-minute bin closes."""
        if not isinstance(utc_seconds, (int, np.integer)):
            raise ValueError("supply Unix seconds for the raw bin start")
        t = int(utc_seconds)
        if t % 600 or (self.last_time is not None and t != self.last_time + 600):
            raise ValueError("expected the next consecutive ten-minute bin")
        raw = np.asarray(raw, dtype=np.float64)
        if raw.shape != self.source_ids.shape or np.isinf(raw).any() or (raw < 0).any():
            raise ValueError(
                "raw grid must match source_ids and contain nonnegative numbers or NaN"
            )
        dt = datetime.fromtimestamp(t, ZONE)
        ordinal, slot = dt.date().toordinal(), dt.hour * 6 + dt.minute // 10
        if ordinal in self.civil_slots and slot in self.civil_slots[ordinal]:
            raise ValueError("ambiguous repeated local clock slot outside the Milan study")
        if self.first_ordinal is None:
            self.first_ordinal = ordinal
        centered = np.log1p(raw) - self.centres
        local = centered[self.target_idx]
        week_slot = self.step % WEEK
        prev_local = self.local[(week_slot - 1) % WEEK]
        hist_mean, hist_sd = self._weekly_baseline(ordinal, slot)
        residual = local - hist_mean
        observed = np.isfinite(centered)
        near, near_cov, near_count = self.group(centered, observed, self.near, self.near_n)
        macro, macro_cov, _ = self.group(centered, observed, self.macro, self.macro_n)
        diff = np.where(self.near & observed, centered - near[:, None], 0.0)
        near_spread = np.where(
            near_cov > 0.5, np.sqrt((diff * diff).sum(axis=1) / np.maximum(near_count, 1)), np.nan
        )
        hour_slot = self.step % 6
        last_near, last_macro = (
            self.near_levels[(hour_slot - 1) % 6],
            self.macro_levels[(hour_slot - 1) % 6],
        )
        _, near_sd6 = column_stats(self.near_levels, minimum=3, ddof=1)
        _, macro_sd6 = column_stats(self.macro_levels, minimum=3, ddof=1)
        phase = (slot * 10) * (2 * np.pi / 1440)
        result = np.empty((len(self.cells), len(FEATURE_NAMES)), dtype=np.float32)
        columns = (
            local,
            self.local[(week_slot - BINS_PER_DAY) % WEEK],
            self.local[week_slot],
            self.centres[self.target_idx],
            np.sin(phase),
            np.cos(phase),
            dt.weekday(),
            hist_mean,
            hist_sd,
            residual,
            residual / np.maximum(hist_sd, 0.05),
            macro,
            macro - last_macro,
            last_macro,
            macro_sd6,
            self.prev_macro_cov,
            last_near,
            near_sd6,
            self.prev_near_spread,
            last_near - prev_local,
            self.prev_near_cov,
        )
        for j, col in enumerate(columns):
            result[:, j] = col
        self.local[week_slot] = local
        self.near_levels[hour_slot], self.macro_levels[hour_slot] = near, macro
        self.prev_near_spread, self.prev_near_cov, self.prev_macro_cov = (
            near_spread,
            near_cov,
            macro_cov,
        )
        self.civil_slots.setdefault(ordinal, {})[slot] = local
        if slot == 0:
            self.civil_slots.pop(ordinal - 8, None)
        self.last_time = t
        self.step += 1
        return result
