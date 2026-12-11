"""Rebuild accuracy, alert counts, and paired intervals from saved study outputs."""
import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261210
N_BOOT = 4000


class Arm(NamedTuple):
    score: str
    stage: int
    policy: str


ARMS = {
    "V0": Arm("archived_tcn", 3, "v0_fixed"),
    "V1": Arm("tcn_near_early", 2, "tcn_near_early"),
    "V2": Arm("tcn_near_hazard", 3, "v2_fixed"),
    "V3_quantile": Arm("tcn_near_hazard", 3, "v3_quantile"),
    "V3_feedback": Arm("tcn_near_hazard", 3, "v3_feedback"),
    "calendar_archived": Arm("archived_calendar", 3, "calendar_fixed"),
    "calendar_fold_fixed": Arm("calendar", 3, "rolling_calendar"),
    "calendar_fold_feedback": Arm("calendar", 3, "calendar_feedback"),
}
COMPARISONS = [
    ("V1", "V0"), ("V2", "V1"), ("V3_quantile", "V2"), ("V3_feedback", "V2"),
    ("V3_feedback", "V3_quantile"), ("V3_feedback", "V0"),
    ("V3_feedback", "calendar_archived"), ("V3_feedback", "calendar_fold_fixed"),
    ("V3_feedback", "calendar_fold_feedback"), ("V0", "calendar_archived"),
]
FOLDS = {"development": ["fold1", "fold2", "fold3"], "stress": ["holiday"]}


def read_table(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def load_origins(archive, period):
    columns = ["time", "cell", "fold", "early", "tcn_near_early", "tcn_near_hazard", "calendar"]
    table = read_table(archive / "stage2/results" / period / "evaluable_predictions.csv.gz", usecols=columns)
    baseline_dir = "followup" if period == "development" else "final_week"
    baseline = read_table(archive / baseline_dir / "scores.csv.gz", usecols=["time", "cell", "tcn", "calendar"])
    baseline = baseline.rename(columns={"tcn": "archived_tcn", "calendar": "archived_calendar"})
    table = table.merge(baseline, on=["time", "cell"], how="left", validate="one_to_one")
    if table.isna().any().any() or not table.early.isin([True, False]).all():
        raise ValueError("Missing probabilities or invalid early-event label")
    table["time"] = pd.to_datetime(table.time, utc=True).dt.tz_convert("Europe/Rome")
    return table.sort_values(["time", "cell"])


def date_weights(fold_lengths):
    """Row zero represents the observed period. Each later row is a paired bootstrap draw."""
    rng = np.random.default_rng(SEED)
    strata = []
    for n in fold_lengths:
        starts = rng.integers(n, size=(N_BOOT, (n + 1) // 2))
        pairs = (starts[:, :, None] + np.array([0, 1])) % n
        sampled_days = pairs.reshape(N_BOOT, -1)[:, :n]
        counts = np.zeros((N_BOOT, n), dtype=np.int64)
        np.add.at(counts, (np.arange(N_BOOT)[:, None], sampled_days), 1)
        strata.append(counts)
    draws = np.concatenate(strata, axis=1)
    return np.vstack([np.ones(draws.shape[1], dtype=np.int64), draws])


def resampled_ap(labels, scores, day_index, weights):
    """Exact AP with tied probabilities and date multiplicities, without re-sorting each draw."""
    # Only thresholds tied to a positive example contribute to the AP integral.
    thresholds = np.unique(-scores[labels])
    if not len(thresholds):
        raise ValueError("Average precision requires at least one positive window")
    n_days = weights.shape[1]
    counts = np.empty((n_days, len(thresholds)), dtype=float)
    positives = np.empty_like(counts)
    for day in range(n_days):
        chosen = day_index == day
        counts[day] = np.searchsorted(np.sort(-scores[chosen]), thresholds, side="right")
        positives[day] = np.searchsorted(np.sort(-scores[chosen & labels]), thresholds, side="right")
    positive_ties = np.diff(positives, axis=1, prepend=0)
    positive_totals = weights @ np.bincount(day_index[labels], minlength=n_days)
    if (positive_totals == 0).any():
        raise ValueError("A date draw contains no positive windows")
    ap = np.empty(len(weights))
    for start in range(0, len(weights), 128):
        rows = slice(start, start + 128)
        sample = weights[rows].astype(float)
        relevant = np.einsum("ij,jk->ik", sample, positives)
        retrieved = np.einsum("ij,jk->ik", sample, counts)
        precision = np.divide(relevant, retrieved, out=np.zeros_like(relevant), where=retrieved > 0)
        added_positives = np.einsum("ij,jk->ik", sample, positive_ties)
        ap[rows] = (precision * added_positives).sum(axis=1) / positive_totals[rows]
    np.testing.assert_allclose(ap[0], average_precision_score(labels, scores), rtol=1e-12)
    return ap


def load_ledgers(archive, period):
    daily, summaries, contrasts = {}, {}, {}
    for stage in (2, 3):
        path = archive / f"stage{stage}/results" / period
        days = read_table(path / "daily.csv").rename(columns={"model": "arm"})
        days["date"] = pd.to_datetime(days.date, utc=True).dt.tz_convert("Europe/Rome")
        daily[stage] = days.set_index(["arm", "fold", "date"], verify_integrity=True).sort_index()
        metrics = read_table(path / "metrics.csv").rename(columns={"model": "arm", "early_event_hits": "early_hits"})
        summaries[stage] = metrics.set_index(["scope", "arm"], verify_integrity=True)
        contrasts[stage] = read_table(path / "contrasts.csv")
    return daily, summaries, contrasts


def check_contrast(scope, candidate, comparator, metric, estimates, previous):
    """Cross-check comparisons that also appear in an earlier study table."""
    if candidate == "V3_feedback" and ARMS[comparator].stage == 3:
        table = previous[3]
        match = table[(table.scope == scope) & (table.comparator == ARMS[comparator].policy) & (table.metric == metric)]
    elif candidate == "V2" and comparator == "V1":
        table = previous[2]
        name = "early_event_recall" if metric == "early_recall" else metric
        match = table[(table.scope == scope) & (table.model_a == "tcn_near_hazard")
                      & (table.model_b == "tcn_near_early") & (table.metric == name)]
    else:
        return
    if len(match):
        np.testing.assert_allclose(estimates, match.iloc[0][["delta", "lo95", "hi95"]].astype(float), atol=1e-12)


def summarize(archive, period):
    table = load_origins(archive, period)
    labels = table.early.to_numpy(dtype=bool)
    fold_names = FOLDS[period]
    scope = "pooled_oof" if period == "development" else "holiday"
    origin_dates = table.time.dt.normalize()
    fold_dates = [pd.DatetimeIndex(origin_dates[table.fold == f].unique()) for f in fold_names]
    dates = pd.DatetimeIndex(np.concatenate([d.to_numpy() for d in fold_dates]))
    expected_lengths = [7, 7, 7] if period == "development" else [8]
    if [len(d) for d in fold_dates] != expected_lengths or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Dates do not match the evaluation folds")
    weights = date_weights(expected_lengths)
    day_index = dates.get_indexer(origin_dates)
    daily, summaries, previous = load_ledgers(archive, period)
    ap_by_score, draws = {}, {}
    arm_rows, pair_rows = [], []
    for name, arm in ARMS.items():
        rows = pd.concat([daily[arm.stage].loc[(arm.policy, f)].loc[d] for f, d in zip(fold_names, fold_dates)])
        if arm.score not in ap_by_score:
            ap_by_score[arm.score] = resampled_ap(labels, table[arm.score].to_numpy(), day_index, weights)

        def sample_count(column):
            return weights @ rows[column].to_numpy(dtype=np.int64)

        hits = sample_count("hits_at_least_20min_before_start")
        events = sample_count("events")
        false_alerts = sample_count("false_alerts")
        exposure = sample_count("grid_days")
        if (events <= 0).any() or (exposure <= 0).any():
            raise ValueError("Empty event or exposure denominator")
        draws[name] = {"AP": ap_by_score[arm.score], "early_hits": hits, "early_recall": hits / events,
                       "false_alerts_per_grid_day": false_alerts / exposure}
        row = dict(period=period, arm=name, score_source=arm.score, ledger_source=f"stage{arm.stage}/{arm.policy}",
                   dates=len(dates), folds=len(fold_names), events=int(events[0]), false_alerts=int(false_alerts[0]),
                   grid_days=int(exposure[0]), valid_windows=len(labels), early_windows=int(labels.sum()))
        for metric, distribution in draws[name].items():
            low, high = np.quantile(distribution[1:], [.025, .975])
            row.update({metric: distribution[0], metric + "_lo95": low, metric + "_hi95": high})
        fields = ["AP", "early_hits", "false_alerts", "grid_days", "events"]
        reference = summaries[arm.stage].loc[(scope, arm.policy), fields]
        np.testing.assert_allclose([row[k] for k in fields], reference.astype(float), atol=1e-12)
        arm_rows.append(row)

    for candidate, comparator in COMPARISONS:
        for metric, distribution in draws[candidate].items():
            delta = distribution - draws[comparator][metric]
            low, high = np.quantile(delta[1:], [.025, .975])
            check_contrast(scope, candidate, comparator, metric, [delta[0], low, high], previous)
            pair_rows.append(dict(period=period, arm_a=candidate, arm_b=comparator, metric=metric, delta=delta[0],
                                  lo95=low, hi95=high, valid_replicates=N_BOOT, seed=SEED, block_days=2))
    return arm_rows, pair_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "research", help="Study evidence directory")
    parser.add_argument("--output", type=Path, default=ROOT / "reports", help="Destination for both CSV tables")
    args = parser.parse_args()
    arms, pairs = [], []
    for period in FOLDS:
        arm_rows, pair_rows = summarize(args.archive, period)
        arms.extend(arm_rows)
        pairs.extend(pair_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("ablation", arms), ("paired_intervals", pairs)]:
        pd.DataFrame(rows).to_csv(args.output / f"{name}.csv", index=False, float_format="%.17g")
        print(f"Wrote {len(rows)} rows to {name}.csv")


if __name__ == "__main__":
    main()
