"""Single-bin Milan feature and frozen-hazard regressions."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

from src.features.stream import StreamFeatures, FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"


def miniature():
    return StreamFeatures([1, 2, 3, 4, 5, 6, 7], [1], np.zeros(7), [(1, 2, 5), (1, 3, 6)])


class IncrementalFeaturesTests(unittest.TestCase):
    def test_peer_inputs_lag_by_one_and_require_strict_majority(self):
        feature = miniature()
        first = 1383260400  # Nov 1 at midnight in Milan
        values = np.ones(7)
        values[1] = np.nan
        start = feature.push(first, values)
        self.assertTrue(np.isnan(start[0, FEATURE_NAMES.index("near_level_lag1")]))
        following = feature.push(first + 600, np.ones(7))
        self.assertTrue(np.isnan(following[0, FEATURE_NAMES.index("near_level_lag1")]))
        self.assertEqual(following[0, FEATURE_NAMES.index("near_coverage_lag1")], 0.5)
        later = feature.push(first + 1200, np.full(7, np.nan))
        self.assertAlmostEqual(later[0, FEATURE_NAMES.index("near_level_lag1")], np.log(2))
        self.assertTrue(np.isnan(later[0, FEATURE_NAMES.index("local_level")]))
        self.assertTrue(np.isnan(later[0, FEATURE_NAMES.index("macro_level")]))

    def test_future_append_and_local_day_week_lags(self):
        first = 1383260400
        a, b = miniature(), miniature()
        rng = np.random.default_rng(73)
        for i in range(1012):
            values = rng.uniform(size=7)
            if i == 0:
                initial = np.log1p(values[0])
            left, right = a.push(first + i * 600, values), b.push(first + i * 600, values)
            np.testing.assert_array_equal(left, right)
            if i == 1008:
                self.assertAlmostEqual(
                    left[0, FEATURE_NAMES.index("local_lag1008")], initial, places=6
                )
        captured = left.copy()
        a.push(first + 1012 * 600, np.full(7, np.nan))
        b.push(first + 1012 * 600, np.full(7, 100.0))
        np.testing.assert_array_equal(captured, left)
        with self.assertRaises(ValueError):
            a.push(first + 1012 * 600, np.zeros(7))


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch required for model inference")
class ArchivedModelTests(unittest.TestCase):
    def test_all_holdout_probabilities_and_selected_feature_row(self):
        import pandas as pd
        from src.models.hazard import FrozenHazard

        stream = StreamFeatures.from_research(RESEARCH)
        hazard = FrozenHazard.from_research(RESEARCH)
        with np.load(RESEARCH / "stage2/results/holiday/tcn_near_hazard_stress.npz") as frozen:
            times, expected, ids = frozen["utc_seconds"], frozen["scores"], frozen["cells"]
        np.testing.assert_array_equal(ids, stream.cells)
        np.testing.assert_array_equal(ids, hazard.cells)
        chunks = []
        for phase in ("extension", "final_week"):
            frame = pd.read_csv(RESEARCH / "data" / phase / "activity.csv.gz", index_col=0)
            frame.index = pd.to_datetime(frame.index, utc=True).as_unit("s").asi8
            frame.columns = frame.columns.astype(int)
            chunks.append(frame.loc[:, stream.source_ids])
        panel = pd.concat(chunks).loc[times[0] - 1043 * 600 : times[-1]]
        np.testing.assert_array_equal(
            panel.index, np.arange(times[0] - 1043 * 600, times[-1] + 600, 600)
        )
        out = []
        selected = None
        for t, raw in zip(panel.index, panel.to_numpy()):
            x = stream.push(int(t), raw)
            if t >= times[0] - 35 * 600:
                probability = hazard.push(x)
                if t >= times[0]:
                    out.append(probability)
            if t == times[100]:
                selected = x[np.flatnonzero(ids == 2327)[0]].copy()
        # Reference features for cell 2327 at the 100th offset on 24 December, in model order.
        reference = [
            0.1233051717,
            0.4007336199,
            0.6315247416,
            1.5094492435,
            -0.9396926165,
            -0.3420201540,
            1.0,
            0.3690406382,
            0.2601855695,
            -0.2457354516,
            -0.9444622397,
            -0.1323274225,
            -0.0338652730,
            -0.0984621495,
            0.0236413628,
            1.0,
            0.3655601144,
            0.1141351089,
            0.0178816970,
            -0.0178763065,
            1.0,
        ]
        np.testing.assert_allclose(selected, reference, rtol=0, atol=1e-7)
        np.testing.assert_allclose(np.asarray(out), expected, rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
