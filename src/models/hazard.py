"""CPU inference for a six-step discrete-time hazard model."""

import importlib.util
from pathlib import Path

import numpy as np
import torch

from src.features.stream import FEATURE_NAMES


class FrozenHazard:
    """Keep 36 bins of history per cell and predict a first crossing at lag 3 through 6."""

    def __init__(self, research_dir, checkpoint):
        root = Path(research_dir)
        spec = importlib.util.spec_from_file_location(
            "milan_hazard_network", root / "stage2/neural.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load model architecture from {root / 'stage2/neural.py'}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.configure()
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        order = ck["common_channels"] + ["near_" + s for s in ck["spatial_slots"]]
        if ck["arm"] != "near" or ck["objective"] != "hazard" or tuple(order) != FEATURE_NAMES:
            raise ValueError("checkpoint is incompatible with the near-hazard feature schema")
        self.network = module.Network("hazard").eval()
        self.network.load_state_dict(ck["weights"])
        self.probabilities = module.probabilities
        self.mean = np.array(ck["mean"], dtype=np.float32)
        self.scale = np.array(ck["scale"], dtype=np.float32)
        self.cells = np.array(ck["cells"], dtype=np.int64)
        self.cutoffs = np.array(ck["cutoffs"], dtype=np.float64)
        self.history = np.zeros(
            (len(self.cells), 2 * len(self.mean), module.LOOKBACK), dtype=np.float32
        )
        self.pointer = 0

    @classmethod
    def from_research(cls, research_dir):
        root = Path(research_dir)
        return cls(root, root / "stage2/results/holiday/models/tcn_near_hazard.pt")

    @torch.inference_mode()
    def push(self, features):
        """Append a completed bin and return one early-crossing probability per target."""
        x = np.asarray(features, dtype=np.float32)
        if x.shape != (len(self.cells), len(self.mean)) or np.isinf(x).any():
            raise ValueError(
                "expected one feature row per target with missing observations marked NaN"
            )
        seen = np.isfinite(x)
        width = len(self.mean)
        self.history[:, :width, self.pointer] = np.where(seen, (x - self.mean) / self.scale, 0.0)
        self.history[:, width:, self.pointer] = seen
        self.pointer = (self.pointer + 1) % self.history.shape[2]
        window = np.concatenate(
            (self.history[:, :, self.pointer :], self.history[:, :, : self.pointer]), axis=2
        )
        logits = self.network(torch.from_numpy(window))
        return self.probabilities(logits, "hazard").numpy().copy()
