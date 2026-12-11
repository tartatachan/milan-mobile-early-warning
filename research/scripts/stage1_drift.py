"""Describe changes in Milan activity, its spatial dependence and a local event marker.

Activity and correlations give all seven weekdays equal weight within each interval.
The December 24-31 interval is an eight-date year-end period; calendar shifts are
descriptive. Cross-cell and cross-pair quartiles describe dispersion, not uncertainty
from independent replications. Date ranges below are local, inclusive dates.
"""

from itertools import combinations
import argparse
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features import choose_peers

DEFAULT_OUTPUT = ROOT.parent / "local-results/stage1"
PERIODS = {
    "train": ("2013-11-01", "2013-11-16"),
    "preholiday": ("2013-12-03", "2013-12-23"),
    "year_end": ("2013-12-24", "2013-12-31"),
}
N_BINS = 144
REFERENCE_DAYS = 7
MIN_WINDOW_VALID = int(np.ceil(0.90 * N_BINS * REFERENCE_DAYS))


def read_panel():
    parts = []
    for subdir in ("", "extension", "final_week"):
        folder = ROOT / "data" / subdir
        file = folder / "activity.csv.gz"
        manifest = json.loads((folder / "manifest.json").read_text())
        assert hashlib.sha256(file.read_bytes()).hexdigest() == manifest["panel_sha256"]
        part = pd.read_csv(file, index_col=0)
        part.index = pd.to_datetime(part.index, utc=True).tz_convert("Europe/Rome")
        part.columns = part.columns.astype(int)
        if parts:
            assert part.columns.equals(parts[0].columns)
        parts.append(part)
    panel = pd.concat(parts)
    assert len(panel.columns) == 225 and not panel.columns.has_duplicates
    assert np.all(np.diff(panel.index.asi8) == pd.Timedelta(minutes=10).value)
    return panel


def quantiles(series):
    return np.quantile(np.asarray(series), [0.25, 0.50, 0.75])


def scoped(frame, target_ids, key):
    return {"panel_225": frame, "targets_24": frame[frame[key].isin(target_ids)]}


def levels(panel, targets, output):
    cell_rows = []
    for name, (start, end) in PERIODS.items():
        p = panel.loc[start:end]
        weekday_means = p.groupby(p.index.dayofweek).mean()
        if weekday_means.isna().any().any() or len(weekday_means) != 7:
            raise ValueError("Unrepresented weekday/cell in level comparison")
        cell_rows.append(
            pd.DataFrame(
                dict(
                    period=name,
                    cell=p.columns,
                    possible_bins=len(p),
                    observed=p.count().values,
                    mean_activity=p.mean().values,
                    weekday_equal_mean=weekday_means.mean().values,
                    median_activity=p.median().values,
                )
            )
        )
    values = pd.concat(cell_rows, ignore_index=True)
    reference = values[values.period == "train"].set_index("cell").weekday_equal_mean
    values["level_vs_train"] = values.weekday_equal_mean / values.cell.map(reference)
    values.to_csv(output / "drift_activity_cells.csv", index=False)
    coverage = []
    changes = []
    for scope, rows in scoped(values, targets, "cell").items():
        for name, group in rows.groupby("period", sort=False):
            lower, median, upper = quantiles(group.level_vs_train)
            coverage.append(
                dict(
                    scope=scope,
                    period=name,
                    cells=len(group),
                    possible_bins=group.possible_bins.sum(),
                    observed=group.observed.sum(),
                    missing=(group.possible_bins - group.observed).sum(),
                    observed_fraction=group.observed.sum() / group.possible_bins.sum(),
                    cell_level_vs_train_q25=lower,
                    cell_level_vs_train_median=median,
                    cell_level_vs_train_q75=upper,
                )
            )
        wide = rows.pivot(index="cell", columns="period", values="weekday_equal_mean")
        for a, b in combinations(PERIODS, 2):
            ratio = wide[b] / wide[a]
            lower, median, upper = quantiles(ratio)
            changes.append(
                dict(
                    scope=scope,
                    earlier=a,
                    later=b,
                    cells=len(ratio),
                    lower_cells=int((ratio < 1).sum()),
                    ratio_q25=lower,
                    paired_level_ratio_median=median,
                    ratio_q75=upper,
                )
            )
    pd.DataFrame(coverage).to_csv(output / "drift_activity_summary.csv", index=False)
    pd.DataFrame(changes).to_csv(output / "drift_activity_changes.csv", index=False)


def correlation_by_triplet(frame, peers):
    """Weighted Pearson; all three series share each row and the same weekday weight."""
    x = frame[peers.cell.tolist()].to_numpy()
    near = frame[peers.neighbor.tolist()].to_numpy()
    far = frame[peers.distant.tolist()].to_numpy()
    valid = np.isfinite(x) & np.isfinite(near) & np.isfinite(far)
    weights = np.zeros(x.shape)
    eligible = np.ones(x.shape[1], dtype=bool)
    for weekday in range(7):
        ii = frame.index.dayofweek == weekday
        counts = valid[ii].sum(axis=0)
        eligible &= counts >= 2
        weights[ii] = valid[ii] / np.maximum(counts, 1)
    weights /= 7
    centred = []
    for arr in (x, near, far):
        available = np.where(valid, arr, 0)
        centred.append(available - (weights * available).sum(axis=0))
    x, near, far = centred
    var_x = (weights * x * x).sum(axis=0)

    def corr(y):
        return (weights * x * y).sum(axis=0) / np.sqrt(
            var_x * (weights * y * y).sum(axis=0)
        )

    return (
        np.where(eligible, corr(near), np.nan),
        np.where(eligible, corr(far), np.nan),
        valid.sum(axis=0),
    )


def space(panel, targets, output):
    training = panel.loc[slice(*PERIODS["train"])]
    peers = choose_peers(training.mean(), panel.columns, min_far_distance=10)
    official = pd.read_csv(ROOT / "results/spatial_controls.csv")
    keys = ["cell", "neighbor", "distant"]
    assert (
        peers.loc[peers.cell.isin(targets), keys]
        .reset_index(drop=True)
        .equals(official[keys])
    )
    log_values = np.log1p(panel)
    changes = log_values.diff()
    slots = pd.Index(changes.index.hour * 6 + changes.index.minute // 10)
    train = changes.loc[slice(*PERIODS["train"])]
    # Only the 16 original training dates estimate the typical increment for each cell and bin.
    typical = train.groupby(train.index.hour * 6 + train.index.minute // 10).median()
    adjusted = changes - pd.DataFrame(
        typical.loc[slots].to_numpy(), index=panel.index, columns=panel.columns
    )
    reps = {
        "log_level": log_values,
        "log_increment": changes,
        "log_increment_clock_adjusted": adjusted,
    }
    records = []
    for method, values in reps.items():
        for period, dates in PERIODS.items():
            frame = values.loc[slice(*dates)]
            near, far, valid = correlation_by_triplet(frame, peers)
            records.append(
                peers[keys].assign(
                    period=period,
                    representation=method,
                    available_triple_bins=valid,
                    total_bins=len(frame),
                    near_r=near,
                    distant_r=far,
                    paired_near_minus_distant=near - far,
                )
            )
    data = pd.concat(records, ignore_index=True)
    # Every headline uses the same complete triples in all three periods and transformations.
    complete = data.near_r.notna() & data.distant_r.notna()
    data["common_pair_set"] = complete.groupby([data[k] for k in keys]).transform("all")
    data.to_csv(output / "drift_spatial_correlations.csv", index=False)
    candidate_sizes = {
        scope: len(rows) for scope, rows in scoped(peers, targets, "cell").items()
    }
    data = data[data.common_pair_set]
    live_fraction = data.available_triple_bins / data.total_bins
    high_coverage = (
        live_fraction.groupby([data[k] for k in keys]).transform("min") >= 0.90
    )
    sensitivity = []
    for scope, rows in scoped(data[high_coverage], targets, "cell").items():
        for (period, rep), group in rows.groupby(
            ["period", "representation"], sort=False
        ):
            sensitivity.append(
                dict(
                    scope=scope,
                    period=period,
                    representation=rep,
                    coverage_min_each_period=0.90,
                    focal_cells=group.cell.nunique(),
                    directed_triples=len(group),
                    near_r_median=group.near_r.median(),
                    distant_r_median=group.distant_r.median(),
                    paired_near_minus_far_median=group.paired_near_minus_distant.median(),
                )
            )
    pd.DataFrame(sensitivity).to_csv(
        output / "drift_spatial_coverage_sensitivity.csv", index=False
    )
    summaries = []
    shifts = []
    for scope, rows in scoped(data, targets, "cell").items():
        for (period, rep), g in rows.groupby(["period", "representation"], sort=False):
            lower, median, upper = quantiles(g.paired_near_minus_distant)
            summaries.append(
                dict(
                    scope=scope,
                    period=period,
                    representation=rep,
                    focal_cells=g.cell.nunique(),
                    candidate_triples=candidate_sizes[scope],
                    directed_triples=len(g),
                    min_common_bins=g.available_triple_bins.min(),
                    median_common_bins=g.available_triple_bins.median(),
                    max_common_bins=g.available_triple_bins.max(),
                    near_r_median=g.near_r.median(),
                    distant_r_median=g.distant_r.median(),
                    near_minus_far_q25=lower,
                    paired_near_minus_far_median=median,
                    near_minus_far_q75=upper,
                    near_gt_far_triples=(g.near_r > g.distant_r).sum(),
                )
            )
        for rep, group in rows.groupby("representation", sort=False):
            wide = group.pivot(
                index=keys,
                columns="period",
                values=["near_r", "distant_r", "paired_near_minus_distant"],
            )
            if wide.isna().any().any():
                raise ValueError("A directed control triple is absent from an interval")
            for a, b in combinations(PERIODS, 2):
                changes = {m: wide[m][b] - wide[m][a] for m in wide.columns.levels[0]}
                g = changes["paired_near_minus_distant"]
                lower, median, upper = quantiles(g)
                shifts.append(
                    dict(
                        scope=scope,
                        representation=rep,
                        earlier=a,
                        later=b,
                        triples=len(g),
                        paired_near_r_shift_median=changes["near_r"].median(),
                        paired_far_r_shift_median=changes["distant_r"].median(),
                        paired_near_minus_far_shift_median=median,
                        gap_shift_q25=lower,
                        gap_shift_q75=upper,
                        declining_gap_triples=(g < 0).sum(),
                    )
                )
    pd.DataFrame(summaries).to_csv(output / "drift_spatial_summary.csv", index=False)
    pd.DataFrame(shifts).to_csv(output / "drift_spatial_changes.csv", index=False)


def markers(panel, targets, output):
    train = panel.loc[slice(*PERIODS["train"])]
    frozen = train.quantile(0.95)
    official = (
        pd.read_csv(ROOT / "results/event_thresholds.csv").set_index("cell").train_p95
    )
    np.testing.assert_allclose(frozen[official.index], official, rtol=1e-12, atol=1e-12)
    # Each local day's threshold uses only earlier complete calendar days,
    # accepting a cell if at least 908 of 1008 bin values were recorded.
    hist = panel.rolling(N_BINS * REFERENCE_DAYS, min_periods=MIN_WINDOW_VALID)
    previous_q95 = hist.quantile(0.95).shift(1).iloc[::N_BINS].copy()
    previous_q95.iloc[:REFERENCE_DAYS, :] = np.nan
    cutoffs = previous_q95.reindex(panel.index.normalize()).set_axis(panel.index)
    results = []
    daily = []
    for name, dates in PERIODS.items():
        for scope, ids in (("panel_225", panel.columns), ("targets_24", targets)):
            d = panel.loc[slice(*dates), ids]
            v = d.to_numpy()
            # First-bin onsets for each period are unscored, consistent with split-local transitions.
            prev = d.shift(1).to_numpy()
            fixed = frozen[ids].to_numpy()
            local = cutoffs.loc[d.index, ids].to_numpy()
            finite = np.isfinite(v)
            prev_valid = np.isfinite(prev)
            above = v > fixed
            frozen_crossing = above & (prev <= fixed)
            local_high = v > local
            # Both samples use today's cutoff, including at midnight.
            local_crossing = local_high & (prev <= local)
            ok_high = finite & np.isfinite(local)
            ok_onset = ok_high & prev_valid
            for date in d.index.normalize().unique():
                pos = d.index.normalize() == date
                eh, eo = ok_high[pos], ok_onset[pos]
                daily.append(
                    dict(
                        scope=scope,
                        period=name,
                        local_date=date.date(),
                        common_onset_denominator=eo.sum(),
                        frozen_common_onsets=(frozen_crossing[pos] & eo).sum(),
                        relative_common_onsets=(local_crossing[pos] & eo).sum(),
                        same_bin_onsets=(
                            local_crossing[pos] & frozen_crossing[pos] & eo
                        ).sum(),
                        common_high_denominator=eh.sum(),
                        frozen_common_high=(above[pos] & eh).sum(),
                        relative_common_high=(local_high[pos] & eh).sum(),
                    )
                )
            for unit, base, f, m in (
                ("high_bin", finite, above, local_high),
                ("onset", finite & prev_valid, frozen_crossing, local_crossing),
            ):
                eligible = base & np.isfinite(local)
                first, second = (f & eligible).sum(), (m & eligible).sum()
                both = (f & m & eligible).sum()
                union = first + second - both
                counts = eligible.sum()
                results.append(
                    dict(
                        scope=scope,
                        period=name,
                        unit=unit,
                        cells=len(ids),
                        days=len(d) // N_BINS,
                        frozen_full_denominator=base.sum(),
                        frozen_full_count=(f & base).sum(),
                        common_denominator=counts,
                        missing_local_threshold_on_valid=base.sum() - counts,
                        frozen_common=first,
                        relative_common=second,
                        same_bin_both=both,
                        frozen_only=first - both,
                        relative_only=second - both,
                        union=union,
                        neither=counts - union,
                        frozen_common_fraction=first / counts,
                        relative_common_fraction=second / counts,
                        jaccard=both / union if union else np.nan,
                    )
                )
    pd.DataFrame(results).to_csv(output / "drift_event_overlap.csv", index=False)
    pd.DataFrame(daily).to_csv(output / "drift_daily.csv", index=False)


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    panel = read_panel()
    targets = pd.read_csv(ROOT / "results/event_thresholds.csv").cell.tolist()
    assert len(targets) == 24 and len(set(targets)) == len(targets)
    levels(panel, targets, output)
    space(panel, targets, output)
    markers(panel, targets, output)
    print("Wrote activity, spatial correlation, and first-crossing diagnostics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output)
