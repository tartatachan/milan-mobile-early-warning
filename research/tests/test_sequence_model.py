"""Sequence-model regressions; run with the CPU PyTorch interpreter."""

import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "optional PyTorch environment required"
)
class SequenceTests(unittest.TestCase):
    def test_first_event_and_censoring(self):
        from sequence_model import onset_labels

        a = np.zeros((16, 3))
        a[4, :] = 4.0
        a[7, :] = 6.0
        a[2, 1] = np.nan
        a[2, 2] = 2.0
        y = onset_labels(a, np.array([2.0, 2.0, 2.0]))
        self.assertEqual(y[0, 0], 1.0)
        self.assertEqual(y[2, 0], 0.0)  # t+2 is first, despite a later t+5
        self.assertEqual(y[0, 2], 1.0)  # equality to threshold is low
        self.assertTrue(np.isnan(y[4, 0]))
        self.assertTrue(np.isnan(y[0:3, 1]).all())
        self.assertTrue(np.isnan(y[-6:]).all())

    def test_score_invariant_to_unavailable_observations(self):
        import torch
        from sequence_model import (
            FIRST,
            SequenceModel,
            configure_cpu,
            feature_views,
            fit_scaler,
            tensors,
        )

        configure_cpu()
        rng = np.random.default_rng(17)
        times = FIRST + np.arange(1200) * 600
        a = rng.lognormal(size=(len(times), 2))
        center, scale = fit_scaler(a[:500])
        row = np.array([1050])
        col = np.array([0])
        a2 = a.copy()
        a2[1051:] *= 1000.0
        a2[:, 1] *= 1000.0
        x, aux = tensors(*feature_views(a, times, center, scale), row, col)
        x2, aux2 = tensors(*feature_views(a2, times, center, scale), row, col)
        self.assertTrue(torch.equal(x, x2))
        self.assertTrue(torch.equal(aux, aux2))
        self.assertAlmostEqual(
            float(aux[0, 2]),
            (np.log1p(a[1050 - 1008, 0]) - center[0]) / scale[0],
            places=5,
        )
        model = SequenceModel().eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x, aux), model(x2, aux2)))

    def test_extending_end_keeps_historical_predictions(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import torch
        from sequence_model import (
            CUTOFF,
            FIRST,
            STOP,
            SequenceModel,
            configure_cpu,
            predict,
        )

        configure_cpu()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            times = np.arange(FIRST, STOP + 86400, 600)
            cells = np.array([2327, 2453])
            activity = np.random.default_rng(31).uniform(
                0, 10, size=(len(times), len(cells))
            )
            np.savez(
                root / "panel.npz",
                activity=activity,
                utc_seconds=times,
                cells=cells,
                cutoffs=[8.0, 9.0],
            )
            torch.save(
                dict(
                    weights=SequenceModel().state_dict(),
                    cells=cells.tolist(),
                    cutoffs=[8.0, 9.0],
                    centers=[1.0, 2.0],
                    scales=[0.7, 1.0],
                ),
                root / "frozen.pt",
            )
            predict(root / "panel.npz", root / "frozen.pt", root / "default.npz")
            predict(
                root / "panel.npz",
                root / "frozen.pt",
                root / "extended.npz",
                "2013-12-25",
            )
            with (
                np.load(root / "default.npz") as old,
                np.load(root / "extended.npz") as new,
            ):
                np.testing.assert_array_equal(
                    old["utc_seconds"], np.arange(CUTOFF, STOP, 600)
                )
                np.testing.assert_array_equal(
                    new["utc_seconds"], times[times >= CUTOFF]
                )
                self.assertEqual(
                    old["scores"].tobytes(),
                    new["scores"][: len(old["scores"])].tobytes(),
                )
            with self.assertRaises(ValueError):
                predict(
                    root / "panel.npz",
                    root / "frozen.pt",
                    root / "bad.npz",
                    "2013-12-26",
                )

    def test_no_future_in_temporal_convolution(self):
        import torch
        from sequence_model import CausalBlock, WIDTH, configure_cpu

        configure_cpu()
        layer = CausalBlock(4)
        x = torch.randn(2, WIDTH, 36)
        altered = x.clone()
        altered[:, :, 19:] = 100.0
        with torch.no_grad():
            self.assertTrue(torch.equal(layer(x)[:, :, :19], layer(altered)[:, :, :19]))


if __name__ == "__main__":
    unittest.main()
