"""Hourly alert thresholds with a daily false-alert budget."""

from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

ZONE = ZoneInfo("Europe/Rome")
STEP_SECONDS = 600
HORIZON = 6
REFERENCE_BINS = 432
SLOTS = 12
TARGET_FALSE_RATE = 0.40
FEEDBACK_GAIN = 0.5


@dataclass(frozen=True)
class Decision:
    """Alerts refer to the input bin and are issued when it closes ten minutes later."""

    cells: np.ndarray
    threshold: float
    tail: float
    hourly_update: bool
    daily_feedback: bool


@dataclass
class Origin:
    day: date | None
    observed: np.ndarray
    low: np.ndarray
    scores: np.ndarray
    issued: np.ndarray


@dataclass
class DayAccount:
    occupied: int
    false_alerts: int
    exposed: np.ndarray


class FeedbackController:
    """Calibrate on historical bins, then call push once per completed bin.

    Each alert reserves one of the day's twelve slots. Six complete subsequent
    bins confirm a hit and release its slot. Missing observations keep it reserved.
    """

    def __init__(self, cells, cutoffs, static_threshold):
        self.cells = np.asarray(cells, dtype=np.int64)
        self.cutoffs = np.asarray(cutoffs, dtype=np.float64)
        if (
            self.cells.ndim != 1
            or not len(self.cells)
            or len(set(self.cells)) != len(self.cells)
            or self.cutoffs.shape != self.cells.shape
            or not np.isfinite(self.cutoffs).all()
        ):
            raise ValueError("Expected distinct target IDs and finite, aligned cutoffs")
        if not np.isfinite(static_threshold):
            raise ValueError("The frozen threshold must be finite")
        self.static_threshold = float(static_threshold)
        self.threshold = self.static_threshold
        self.pending = deque()
        self.reference = deque(maxlen=REFERENCE_BINS)
        self.accounts = {}
        self.cool_until = np.zeros(self.cells.shape, dtype=np.int64)
        self.next_time = None
        self.start_date = None
        self.p0 = None
        self.tail = None

    def _inputs(self, timestamp, activity, scores):
        timestamp = int(timestamp)
        if timestamp % STEP_SECONDS or (self.next_time is not None and timestamp != self.next_time):
            raise ValueError("Expected the next consecutive ten-minute UTC timestamp")
        x = np.asarray(activity, dtype=float)
        p = np.asarray(scores, dtype=float)
        if (
            x.shape != self.cells.shape
            or p.shape != self.cells.shape
            or np.isinf(x).any()
            or not np.isfinite(p).all()
            or (p < 0).any()
            or (p > 1).any()
        ):
            raise ValueError("Invalid activity or probabilities on the target grid")
        observed = np.isfinite(x)
        return observed, observed & (x <= self.cutoffs), p

    def _settle(self, observed, low):
        """Complete the origin six bins back once the current bin has closed."""
        if len(self.pending) < HORIZON:
            return 0, 0
        origin = self.pending.popleft()
        valid = origin.low & observed
        negative = origin.low & low
        for item in self.pending:
            valid &= item.observed
            negative &= item.low
        confirmed_scores = origin.scores[negative]
        self.reference.append(confirmed_scores)
        if origin.day in self.accounts:
            account = self.accounts[origin.day]
            account.exposed |= valid
            account.false_alerts += int(np.count_nonzero(origin.issued & negative))
            account.occupied -= int(np.count_nonzero(origin.issued & valid & ~negative))
        return len(confirmed_scores), int((confirmed_scores >= self.static_threshold).sum())

    def calibrate(self, utc_seconds, activity, scores):
        timestamps = np.asarray(utc_seconds)
        x, p = np.asarray(activity, dtype=float), np.asarray(scores, dtype=float)
        if (
            self.next_time is not None
            or timestamps.ndim != 1
            or len(timestamps) < HORIZON + 1
            or x.shape != (len(timestamps), len(self.cells))
            or p.shape != x.shape
        ):
            raise ValueError(
                "Expected an unused controller and a complete historical calibration panel"
            )
        # Validate the full calibration prefix before advancing its rolling state.
        timestamps = np.asarray([int(t) for t in timestamps], dtype=np.int64)
        if (
            timestamps[0] % STEP_SECONDS
            or not np.all(np.diff(timestamps) == STEP_SECONDS)
            or np.isinf(x).any()
            or not np.isfinite(p).all()
            or ((p < 0) | (p > 1)).any()
        ):
            raise ValueError("Invalid calibration timestamps, activity or probabilities")
        release = datetime.fromtimestamp(int(timestamps[-1]) + STEP_SECONDS, ZONE)
        if release.hour or release.minute:
            raise ValueError("Deployment begins at local midnight after calibration")
        n = above = 0
        empty = np.zeros(self.cells.shape, dtype=bool)
        for ts, values, ranks in zip(timestamps, x, p):
            observed, low, prob = self._inputs(ts, values, ranks)
            count, exceedances = self._settle(observed, low)
            n += count
            above += exceedances
            self.pending.append(Origin(None, observed, low, prob.copy(), empty))
            self.next_time = int(ts) + STEP_SECONDS
        self.start_date = release.date()
        self.p0 = float(np.clip((above + 0.5) / (n + 1), 0.001, 0.05))
        self.tail = self.p0
        return self

    def _set_hourly_threshold(self, day, feedback_due):
        if feedback_due:
            yesterday = self.accounts[day - timedelta(days=1)]
            grid_days = int(yesterday.exposed.sum())
            if grid_days:
                false_rate = yesterday.false_alerts / grid_days
                correction = np.exp(
                    FEEDBACK_GAIN * (TARGET_FALSE_RATE - false_rate) / TARGET_FALSE_RATE
                )
                self.tail = float(
                    np.clip(self.tail * correction, max(0.001, self.p0 / 4), min(0.05, 4 * self.p0))
                )
        confirmed = np.concatenate(self.reference) if self.reference else np.empty(0)
        self.threshold = (
            float(np.quantile(confirmed, 1 - self.tail, method="linear"))
            if len(confirmed)
            else self.static_threshold
        )

    def push(self, utc_seconds, activity, scores):
        if self.start_date is None:
            raise RuntimeError("Call calibrate before deployment")
        ts = int(utc_seconds)
        obs, low, prob = self._inputs(ts, activity, scores)
        now = datetime.fromtimestamp(ts, ZONE)
        day = now.date()
        if day not in self.accounts:
            self.accounts[day] = DayAccount(0, 0, np.zeros(self.cells.shape, dtype=bool))
            for key in list(self.accounts):
                if key < day - timedelta(days=1):
                    del self.accounts[key]
        hourly = now.minute == 0
        feedback = hourly and now.hour == 1 and day > self.start_date
        # Hourly thresholds use outcomes available before this bin starts.
        if hourly:
            self._set_hourly_threshold(day, feedback)
        self._settle(obs, low)
        account = self.accounts[day]
        candidates = np.flatnonzero(low & (prob >= self.threshold) & (ts >= self.cool_until))
        if candidates.size:
            order = np.lexsort((self.cells[candidates], -prob[candidates]))
            winners = candidates[order[: SLOTS - account.occupied]]
        else:
            winners = candidates
        flags = np.zeros_like(low)
        flags[winners] = True
        self.cool_until[winners] = ts + HORIZON * STEP_SECONDS
        account.occupied += len(winners)
        if not 0 <= account.occupied <= SLOTS:
            raise RuntimeError("Reservation count outside the daily guard")
        self.pending.append(Origin(day, obs, low, prob.copy(), flags))
        self.next_time = ts + STEP_SECONDS
        return Decision(self.cells[winners], self.threshold, self.tail, hourly, feedback)
