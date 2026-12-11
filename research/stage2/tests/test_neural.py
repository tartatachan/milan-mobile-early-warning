"""Run with the CPU PyTorch environment from the repository root."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU PyTorch required")
class NeuralTests(unittest.TestCase):
    def test_first_high_and_censoring(self):
        from stage2.neural import targets

        activity = np.zeros((16, 3))
        activity[4] = 4.0
        activity[7] = 5.0
        activity[2, 1] = np.nan
        activity[2, 2] = 2.0
        lag = targets(activity, np.array([2.0, 2.0, 2.0]))
        self.assertEqual(lag[0, 0], 4)
        self.assertEqual(lag[2, 0], 2)  # ignores the later t+5 high
        self.assertEqual(lag[0, 2], 4)  # threshold equality is low
        self.assertTrue(np.all(lag[:3, 1] == -1))
        self.assertTrue(np.all(lag[-6:] == -1))
        self.assertTrue(
            np.all(targets(activity[:10], np.array([2.0, 2.0, 2.0]))[-6:] == -1)
        )

    def test_discrete_hazard_score_and_risk_set(self):
        import torch
        from stage2.neural import loss_value, probabilities, configure

        configure()
        logits = torch.zeros(3, 6, dtype=torch.float64, requires_grad=True)
        lag = torch.tensor([1, 3, 0])
        loss = loss_value(logits, lag, "hazard")
        self.assertAlmostEqual(float(loss.detach()), (1 + 3 + 6) / 3 * np.log(2))
        loss.backward()
        self.assertTrue(torch.all(logits.grad[0, 1:] == 0))
        self.assertTrue(torch.all(logits.grad[1, 3:] == 0))
        self.assertTrue(torch.all(logits.grad[2] > 0))
        np.testing.assert_allclose(
            probabilities(logits.detach(), "hazard"), 2**-2 - 2**-6
        )

    def test_auxiliary_four_future_leads_and_scale(self):
        from stage2.neural import amplitude_target, aux_scaler

        sample = np.arange(42.0).reshape(14, 3)
        cut = np.array([3.0, 4.0, 5.0])
        scale = aux_scaler(sample[:5])
        row, col = np.array([1, 2]), np.array([0, 2])
        result = amplitude_target(sample, row, col, cut, scale)
        expected = [
            [
                (np.log1p(sample[t + h, c]) - np.log1p(cut[c]))
                / np.std(np.log1p(sample[:5, c]))
                for h in (3, 4, 5, 6)
            ]
            for t, c in zip(row, col)
        ]
        np.testing.assert_allclose(result, expected, rtol=1e-7, atol=1e-7)

    def test_feature_slots_control_masks_and_causal_windows(self):
        from stage2.neural import COMMON, SPATIAL, midnight, read_panel, scaler, windows

        cells = np.array([4, 7])
        names = list(COMMON) + [
            f"{prefix}_{key}"
            for prefix in ("near", "far", "now_near")
            for key in SPATIAL
        ]
        times = midnight("2013-11-01") + 600 * np.arange(144)
        rng = np.random.default_rng(7)
        x = rng.normal(size=(144, len(cells), len(names))).astype(np.float32)
        with TemporaryDirectory() as path:
            raw = Path(path) / "test.npz"
            np.savez(
                raw,
                X=x,
                utc_seconds=times,
                feature_names=names,
                cells=cells,
                cutoffs=[2.0, 3.0],
            )
            control, *_ = read_panel(raw, "control", "2013-11-02", False)
            near, *_ = read_panel(raw, "near", "2013-11-02", False)
            far, *_ = read_panel(raw, "far", "2013-11-02", False)
        self.assertTrue(np.isnan(control[..., len(COMMON) :]).all())
        np.testing.assert_array_equal(
            control[..., : len(COMMON)], near[..., : len(COMMON)]
        )
        np.testing.assert_array_equal(
            near[..., -1], x[..., names.index("near_coverage_lag1")]
        )
        np.testing.assert_array_equal(
            far[..., -1], x[..., names.index("far_coverage_lag1")]
        )
        frozen = scaler(near[:80])
        old = windows(near, *frozen)[100, 0].copy()
        near[101:] = 99.0
        np.testing.assert_array_equal(old, windows(near, *frozen)[100, 0])


if __name__ == "__main__":
    unittest.main()
