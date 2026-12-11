"""Fixed folds and causal feature panel assembly for the Stage 2 comparison."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage2.features import build

OUT = ROOT / "stage2/results"
TZ = "Europe/Rome"
SEED = 20261210
FIT_START = "2013-11-17"
FOLDS = {
    "fold1": ("2013-11-25", "2013-12-03", "2013-12-10"),
    "fold2": ("2013-12-03", "2013-12-10", "2013-12-17"),
    "fold3": ("2013-12-10", "2013-12-17", "2013-12-24"),
    "holiday": ("2013-12-17", "2013-12-24", "2014-01-01"),
}
TREE = [
    "calendar",
    "tree_local_early",
    "tree_residual_early",
    "tree_control_early",
    "tree_near_early",
    "tree_far_early",
    "tree_near_now",
    "tree_far_now",
    "tree_near_hazard",
    "tree_far_hazard",
]
NEURAL = [
    "tcn_control_early",
    "tcn_near_early",
    "tcn_far_early",
    "tcn_near_hazard",
    "tcn_far_hazard",
    "tcn_near_aux",
    "tcn_far_aux",
]
MODELS = TREE + NEURAL
CONTRASTS = [
    ("tree_near_early", "tree_far_early"),
    ("tree_near_early", "tree_control_early"),
    ("tcn_near_early", "tcn_far_early"),
    ("tcn_near_early", "tcn_control_early"),
    ("tree_near_now", "tree_far_now"),
    ("tree_near_hazard", "tree_near_early"),
    ("tcn_near_hazard", "tcn_near_early"),
    ("tcn_near_aux", "tcn_near_early"),
    ("tree_near_hazard", "tree_far_hazard"),
    ("tcn_near_hazard", "tcn_far_hazard"),
    ("tcn_near_aux", "tcn_far_aux"),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp(day):
    return pd.Timestamp(day, tz=TZ)


def cutoffs():
    return pd.read_csv(
        ROOT / "results/event_thresholds.csv", index_col=0, float_precision="round_trip"
    ).train_p95


def panel(include_holiday=False):
    paths = [ROOT / "data", ROOT / "data/extension"]
    if include_holiday:
        paths.append(ROOT / "data/final_week")
    parts = []
    for where in paths:
        path = where / "activity.csv.gz"
        if (
            sha(path)
            != json.loads((where / "manifest.json").read_text())["panel_sha256"]
        ):
            raise ValueError(f"Data file differs from published run: {path}")
        day = pd.read_csv(path, index_col=0)
        day.index = pd.to_datetime(day.index, utc=True).tz_convert(TZ)
        day.columns = day.columns.astype(int)
        parts.append(day)
    frame = pd.concat(parts)
    last = timestamp("2014-01-01" if include_holiday else "2013-12-24")
    assert frame.index.equals(
        pd.date_range(timestamp("2013-11-01"), last, inclusive="left", freq="10min")
    )
    return frame


def prepare(include_holiday=False):
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "cache"
    cache.mkdir(exist_ok=True)
    activity, levels = panel(include_holiday), cutoffs()
    features, matching = build(activity, levels.index.tolist())
    expected = pd.MultiIndex.from_product(
        [activity.index, levels.index], names=["time", "cell"]
    )
    if not features.index.equals(expected):
        if (
            not features.index.is_unique
            or len(expected.difference(features.index))
            or len(features) != len(expected)
        ):
            raise AssertionError("Feature keys differ from the target grid-clock")
        features = features.reindex(expected)
    values = dict(
        X=features.to_numpy(dtype=np.float32).reshape(len(activity), len(levels), -1),
        feature_names=np.asarray(features.columns, dtype=str),
        utc_seconds=activity.index.as_unit("s").asi8,
        cells=levels.index.to_numpy(),
        activity=activity[levels.index].to_numpy(),
        cutoffs=levels.to_numpy(),
    )
    path = cache / ("stress.npz" if include_holiday else "development.npz")
    if include_holiday:
        with np.load(cache / "development.npz") as old:
            for k in ["X", "activity", "utc_seconds"]:
                # Exact equality, including identical missing-value locations.
                np.testing.assert_array_equal(
                    values[k][: len(old[k])], old[k], err_msg=k
                )
            for k in ["cells", "feature_names", "cutoffs"]:
                np.testing.assert_array_equal(values[k], old[k])
        previous = pd.read_csv(OUT / "peer_matching.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(
            previous,
            matching.reset_index(drop=True),
            check_dtype=False,
            atol=1e-13,
            rtol=1e-13,
        )
    else:
        matching.to_csv(OUT / "peer_matching.csv", index=False, float_format="%.17g")
        for fold, (cal, _, _) in FOLDS.items():
            stop = activity.index < timestamp(cal)
            subset = {
                k: (v[stop] if k in ["X", "activity", "utc_seconds"] else v)
                for k, v in values.items()
            }
            np.savez(cache / f"{fold}_fit.npz", **subset)
    np.savez(path, **values)
    return path
