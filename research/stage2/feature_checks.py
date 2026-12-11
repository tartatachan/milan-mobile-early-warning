"""Verify frozen Stage 2 features using November 1–18 only; save a reproducible audit."""

import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage2.features import build, spatial_features, training_block

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "stage2"


def november_panel():
    cells = pd.read_csv(ROOT / "data/cells.csv").cell_id.to_list()
    days = []
    for i in range(1, 19):
        date = dt.date(2013, 11, i)
        path = ROOT / "data/daily" / f"{date}.csv.gz"
        # Also support a clean build that retained the original merged panel only.
        if not path.is_file():
            end = pd.Timestamp("2013-11-19", tz="Europe/Rome")
            combined = pd.read_csv(
                ROOT / "data/activity.csv.gz", index_col=0, nrows=18 * 144
            )
            combined.columns = combined.columns.astype(int)
            combined.index = pd.to_datetime(combined.index, utc=True).tz_convert(
                "Europe/Rome"
            )
            assert combined.index.max() < end and len(combined) == 18 * 144
            return combined
        receipt = json.loads(path.with_suffix(".json").read_text())
        assert (
            receipt["cells"] == cells
            and hashlib.sha256(path.read_bytes()).hexdigest()
            == receipt["output_sha256"]
        )
        with gzip.open(path, "rt") as file:
            days.append(
                pd.read_csv(file, header=None, index_col=0, names=["time", *cells])
            )
    panel = pd.concat(days)
    panel.index = pd.to_datetime(panel.index, utc=True).tz_convert("Europe/Rome")
    return panel


def main():
    panel = november_panel()
    ids = pd.read_csv(ROOT / "results/event_thresholds.csv").cell.to_list()
    data, matches = build(panel, ids)
    assert data.index.names == ["time", "cell"] and data.index.is_unique
    assert len(data) == len(panel) * len(ids) and (data.dtypes == "float32").all()
    assert (
        data.columns.is_unique
        and np.isfinite(data.to_numpy()[~data.isna().to_numpy()]).all()
    )
    near_suffix = [s.removeprefix("near_") for s in data if s.startswith("near_")]
    far_suffix = [s.removeprefix("far_") for s in data if s.startswith("far_")]
    now_near = [s.removeprefix("now_near_") for s in data if s.startswith("now_near_")]
    now_far = [s.removeprefix("now_far_") for s in data if s.startswith("now_far_")]
    assert near_suffix == far_suffix and now_near == now_far

    for cell, m in matches.groupby("cell"):
        near = set(m.neighbor)
        far = set(m.distant)
        y, x = divmod(cell - 1, 100)
        exact_near = {
            d
            for d in panel
            if max(abs((d - 1) // 100 - y), abs((d - 1) % 100 - x)) == 1
        }
        assert near == exact_near and len(near) == len(far) == len(m)
        assert near.isdisjoint(far) and cell not in near | far
        assert m.far_manhattan.min() >= 10

    # Change all future dimensions only after both the matching and tested origin.
    cut = panel.index[-65]
    changed = panel.copy()
    changed.loc[changed.index > cut] = changed.loc[changed.index > cut] * 3 + 17
    alt, alt_matches = build(changed, ids)
    pd.testing.assert_frame_equal(matches, alt_matches, check_exact=True)
    pd.testing.assert_frame_equal(data.loc[:cut], alt.loc[:cut], check_exact=True)

    # Vary all current near readings of one focal target. Its far control, local,
    # sampled-area aggregate, and both history-only arms must be unaffected at t.
    cell = ids[0]
    m = matches[matches.cell.eq(cell)]
    t = panel.index[-49]
    nears, fars = m.neighbor.tolist(), m.distant.tolist()
    changed = panel.copy()
    changed.loc[t, nears] = changed.loc[t, nears] * 3 + 17
    alt, _ = build(changed, [cell])
    locked = [name for name in data if not name.startswith("now_near_")]
    pd.testing.assert_series_equal(
        data.loc[(t, cell), locked], alt.loc[(t, cell), locked], check_exact=True
    )
    assert alt.at[(t, cell), "now_near_level"] != data.at[(t, cell), "now_near_level"]
    next_bin = t + pd.Timedelta(minutes=10)
    assert (
        alt.at[(next_bin, cell), "near_level_lag1"]
        != data.at[(next_bin, cell), "near_level_lag1"]
    )

    # Check actual values for both temporal alignments, reversing group roles
    # through the same group reducer instead of just comparing column counts.
    logs = np.log1p(panel)
    centers = training_block(logs).mean()
    centered = logs - centers
    for prefix, group in (("far", fars), ("near", nears)):
        lagged, current = spatial_features(centered[group], centered[cell])
        for reference, output_prefix in (
            (lagged, prefix + "_"),
            (current, "now_" + prefix + "_"),
        ):
            actual = data.xs(cell, level="cell")[
                [output_prefix + s for s in reference.columns]
            ]
            np.testing.assert_allclose(
                actual, reference, rtol=1e-6, atol=1e-6, equal_nan=True
            )

    # The seven matched historical slots exclude t and the current local day.
    history = centered.loc[[t - pd.Timedelta(days=d) for d in range(1, 8)], cell]
    expected_z = (centered.at[t, cell] - history.mean()) / max(0.05, history.std())
    np.testing.assert_allclose(data.at[(t, cell), "residual_z"], expected_z, rtol=1e-6)

    # Check the target and both spatial groups are excluded from the shared
    # current macro by perturbing their union while leaving all other cells fixed.
    changed = panel.copy()
    union = [cell, *nears, *fars]
    changed.loc[t, union] = changed.loc[t, union] * 3 + 17
    alt, _ = build(changed, [cell])
    macro = [s for s in data.columns if s.startswith("macro_")]
    pd.testing.assert_series_equal(
        data.loc[(t, cell), macro], alt.loc[(t, cell), macro], check_exact=True
    )
    expected_macro = centered.loc[t].drop(index=union).mean()
    np.testing.assert_allclose(
        data.at[(t, cell), "macro_level"], expected_macro, rtol=1e-6
    )

    matches.to_csv(HERE / "spatial_matching.csv", index=False)
    balance = {}
    for name, all_cost in (
        ("matching_cost", "all_candidate_median_cost"),
        ("abs_z_mean_gap", "all_candidate_median_abs_z_mean_gap"),
        ("abs_z_sd_gap", "all_candidate_median_abs_z_sd_gap"),
        ("hourly_shape_rmse", "all_candidate_median_shape_rmse"),
    ):
        balance[name] = dict(
            matched_median=float(matches[name].median()),
            median_of_candidate_medians=float(matches[all_cost].median()),
        )
    report = dict(
        audit_data="2013-11-01 through 2013-11-18 local; no December inputs",
        matching_normalization="2013-11-01 through 2013-11-16, 2304 ten-minute bins",
        rows=len(data),
        columns=data.columns.tolist(),
        cells=len(ids),
        sampled_cells=len(panel.columns),
        directed_matches=len(matches),
        near_count_range=[
            int(v)
            for v in [
                matches.groupby("cell").size().min(),
                matches.groupby("cell").size().max(),
            ]
        ],
        minimum_far_manhattan=int(matches.far_manhattan.min()),
        match_bias_metrics=balance,
        symmetry_lag_suffixes=near_suffix,
        symmetry_now_suffixes=now_near,
        shape_cost="squared standardized mean difference + squared standardized SD difference + mean squared hourly shape difference",
        temporal_checks=[
            "all future activity perturbed after training, earlier features identical",
            "current neighbor perturbation leaves lagged arms and shared controls unchanged",
            "next bin's lagged neighbor feature responds",
            "near/far feature values agree with same reducer",
            "seven previous days' same-slot scaling independently reconstructed",
            "joint target/near/far current perturbation leaves macro exactly unchanged",
        ],
        matching_sha256=hashlib.sha256(
            (HERE / "spatial_matching.csv").read_bytes()
        ).hexdigest(),
    )
    (HERE / "feature_checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "rows",
                    "cells",
                    "directed_matches",
                    "minimum_far_manhattan",
                    "match_bias_metrics",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
