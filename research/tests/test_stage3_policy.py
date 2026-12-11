"""Synthetic clocks, maturities, budget decisions and day transitions."""

import unittest

import numpy as np
import pandas as pd

from budget_guard import issue_alerts
from stage3.policy import replay


def fixture(days=7, n_cells=16):
    rng = np.random.default_rng(771)
    clock = pd.date_range(
        "2013-11-01", periods=days * 144, freq="10min", tz="Europe/Rome"
    )
    cells = (np.arange(n_cells) + 1)[::-1]
    x = rng.lognormal(size=(len(clock), n_cells))
    x[rng.random(x.shape) < 0.016] = np.nan
    activity = pd.DataFrame(x, index=clock, columns=cells)
    scores = pd.DataFrame(
        rng.choice(np.linspace(0, 1, 51), size=x.shape), index=clock, columns=cells
    )
    cut = pd.Series(3.0, index=cells)
    return activity, scores, cut, clock[4 * 144]


class PolicyTests(unittest.TestCase):
    def test_fixed_matches_original_ledger_and_capacity(self):
        a, p, cut, start = fixture()
        days = a.loc[start:].index.normalize().unique()
        for threshold in (0.08, 0.78, np.inf):
            original = issue_alerts(
                a.loc[start:],
                p.loc[start:],
                cut,
                pd.Series(threshold, index=days),
                daily_slots=12,
            )
            simulated, hours = replay(a, p, cut, start, threshold, "fixed")
            pd.testing.assert_frame_equal(simulated, original)
            self.assertTrue(hours.threshold.eq(threshold).all())
            self.assertEqual(len(hours), len(days) * 24)

    def test_maturation_reference_and_linear_quantiles(self):
        a, p, cut, start = fixture(days=6, n_cells=4)
        # The negative status of this origin depends on the current (unknown) bin.
        k = a.index.get_loc(start)
        a.iloc[k - 6 : k + 1, 0] = 0
        p.iloc[k - 6, 0] = 100.0
        stop = a.index[-1] + pd.Timedelta(minutes=10)
        subset, hours = replay(a, p, cut, start, 0.95, "quantile")
        self.assertEqual(subset.index[-1] + pd.Timedelta(minutes=10), stop)
        x, scores = a.to_numpy(), p.to_numpy()
        threshold = cut.to_numpy()

        def reference(left, right):
            chosen, latest = [], pd.NaT
            for j in range(left, right):
                lows = (x[j : j + 7] <= threshold).all(axis=0)
                if lows.any():
                    chosen.extend(scores[j, lows])
                    latest = a.index[j]
            return np.array(chosen), latest

        cal, _ = reference(0, k - 6)
        p0 = np.clip(((cal >= 0.95).sum() + 0.5) / (len(cal) + 1), 0.001, 0.05)
        for row in hours.itertuples():
            i = a.index.get_loc(row.time)
            vals, latest = reference(i - 6 - 432, i - 6)
            self.assertEqual(row.n_reference, len(vals))
            self.assertEqual(row.latest_ref_origin, latest)
            self.assertEqual(row.p0, p0)
            self.assertEqual(row.threshold, np.quantile(vals, 1 - p0))
            self.assertLessEqual(latest, row.time - pd.Timedelta(minutes=70))

    def test_settled_last_bin_from_previous_day_enters_first_review(self):
        a, p, cut, start = fixture(days=6, n_cells=2)
        a.iloc[:] = 0.0
        k = a.index.get_loc(start)
        p.loc[start:] = -1.0
        p.iloc[k + 143, 0] = 2.0
        flags, hours = replay(a, p, cut, start, 0.98, "feedback")
        day2 = start + pd.Timedelta(days=1)
        self.assertEqual(int(flags.loc[flags.index < day2].to_numpy().sum()), 1)
        r = hours.loc[hours.time == day2 + pd.Timedelta(hours=1)].iloc[0]
        self.assertEqual(r.feedback_false, 1)
        self.assertEqual(r.feedback_grid_days, 2)
        self.assertEqual(r.feedback_day, start)
        expected = np.clip(
            r.p0 * np.exp(0.5 * (0.40 - 0.5) / 0.40),
            max(0.001, r.p0 / 4),
            min(0.05, 4 * r.p0),
        )
        self.assertAlmostEqual(r["tail"], expected)
        self.assertTrue(hours.loc[hours.time < r.time].feedback_day.isna().all())

    def test_append_and_future_perturbations_leave_prefix_unchanged(self):
        a, p, cut, start = fixture(days=7, n_cells=6)
        edge = start + pd.Timedelta(days=1, hours=3)
        j = a.index.get_loc(edge)
        altered_a, altered_p = a.copy(), p.copy()
        altered_a.iloc[j:] = 500.0
        altered_p.iloc[j:] = 1.0
        for mode in ("fixed", "quantile", "feedback"):
            flags, hours = replay(a, p, cut, start, 0.95, mode)
            prefix, past = replay(a.iloc[:j], p.iloc[:j], cut, start, 0.95, mode)
            changed, history = replay(altered_a, altered_p, cut, start, 0.95, mode)
            pd.testing.assert_frame_equal(prefix, flags.loc[flags.index < edge])
            pd.testing.assert_frame_equal(
                past, hours.loc[hours.time < edge].reset_index(drop=True)
            )
            pd.testing.assert_frame_equal(prefix, changed.loc[changed.index < edge])
            # The threshold at edge is determined before the bin at edge is measured.
            pd.testing.assert_frame_equal(
                hours.loc[hours.time <= edge], history.loc[history.time <= edge]
            )

    def test_empty_reference_and_zero_previous_day_exposure(self):
        a, p, cut, start = fixture(days=6, n_cells=3)
        a.iloc[:] = np.nan
        for mode in ("quantile", "feedback"):
            flags, hours = replay(a, p, cut, start, np.inf, mode)
            self.assertFalse(flags.to_numpy().any())
            self.assertTrue(hours.threshold.eq(np.inf).all())
            self.assertTrue(hours.latest_ref_origin.isna().all())
            self.assertTrue(hours.n_reference.eq(0).all())
            self.assertTrue(hours["tail"].eq(0.05).all())
            if mode == "feedback":
                review = hours.dropna(subset=["feedback_day"]).iloc[0]
                self.assertEqual(review.feedback_grid_days, 0)
                self.assertEqual(review.feedback_false, 0)
                self.assertEqual(review["tail"], review.p0)


if __name__ == "__main__":
    unittest.main()
