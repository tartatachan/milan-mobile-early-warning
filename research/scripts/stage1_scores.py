"""Diagnose the archived Milan TCN's early-warning scores, without fitting a model.

Rows are eligible low activity origins with a known six-bin horizon inside a split.
A positive's first future high is three to six bins away. Negatives include highs
one or two bins away and horizons with no high. Frozen-threshold counts measure
score exceedances before cross-cell quotas and per-cell cooldowns.

AP at selection prevalence p* uses weight p*/p for each positive and
(1-p*)/(1-p) for each negative from a period with empirical prevalence p.
The within-class score order and empirical distributions are unchanged.
"""

import hashlib
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT.parent / "local-results/stage1"
TZ = "Europe/Rome"
PERIODS = {
    "calibration": ("2013-11-25", "2013-12-03", "data", "followup"),
    "selection": ("2013-12-03", "2013-12-24", "data/extension", "followup"),
    "final": ("2013-12-24", "2014-01-01", "data/final_week", "final_week"),
}
QUANTILES = (5, 25, 50, 75, 90, 95, 99)


def archive_inputs():
    checked = {}
    for archive in ("followup", "final_week"):
        audit = json.loads((ROOT / archive / "audit.json").read_text())
        if not audit["verified"]:
            raise ValueError(f"Unverified archive: {archive}")
        for name, expected in audit["sha256"].items():
            if name not in checked:
                checked[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            if checked[name] != expected:
                raise ValueError(f"Archive hash mismatch: {name}")
    meta = json.loads((ROOT / "final_week/run.json").read_text())
    levels = pd.read_csv(
        ROOT / meta["cutoff_file"], index_col="cell", float_precision="round_trip"
    ).train_p95
    for archive in ("followup", "final_week"):
        schedule = pd.read_csv(
            ROOT / archive / "thresholds.csv", float_precision="round_trip"
        )
        fixed = schedule.loc[(schedule.model == "tcn") & (schedule.policy == "fixed")]
        if fixed.empty or not fixed.threshold.eq(meta["thresholds"]["tcn"]).all():
            raise ValueError("Archived fixed TCN thresholds do not match")
    return levels, meta["thresholds"]["tcn"]


def local_times(times):
    return pd.to_datetime(times, utc=True).tz_convert(TZ)


def load_period(name, levels):
    start, end, panel_dir, archive = PERIODS[name]
    grid = pd.date_range(start, end, freq="10min", inclusive="left", tz=TZ)
    source = pd.read_csv(ROOT / panel_dir / "activity.csv.gz", index_col=0)
    source.index = local_times(source.index)
    source.columns = source.columns.astype(int)
    activity = source.loc[grid, levels.index]
    scores = pd.read_csv(
        ROOT / archive / "scores.csv.gz",
        usecols=["time", "cell", "tcn"],
        float_precision="round_trip",
    )
    scores["time"] = local_times(pd.Index(scores.time))
    scores = scores.pivot(index="time", columns="cell", values="tcn").loc[
        grid, levels.index
    ]
    if (
        not np.isfinite(scores).all().all()
        or (scores < 0).any().any()
        or (scores > 1).any().any()
    ):
        raise ValueError("Missing or invalid archived TCN probabilities")
    return activity, scores, archive


def label_origins(activity, levels):
    """Return first-high lag, with 0 for no high and -1 for a censored/ineligible row."""
    x = activity.to_numpy()
    low = np.isfinite(x) & (x <= levels.to_numpy())
    high = np.isfinite(x) & ~low
    lag = np.full(x.shape, -1, dtype=np.int8)
    future = np.lib.stride_tricks.sliding_window_view(x[1:], 6, axis=0)
    valid = low[:-6] & np.isfinite(future).all(axis=-1)
    crossed = future > levels.to_numpy()[None, :, None]
    first = np.where(crossed.any(axis=-1), 1 + crossed.argmax(axis=-1), 0)
    lag[:-6] = np.where(valid, first, -1)
    observed = int((low[:-1] & high[1:]).sum())
    return lag, observed


def check_archived_metrics(name, scores, lag, onsets, record):
    """Recompute every TCN summary field for every policy from the saved issue ledger."""
    archive = PERIODS[name][3]
    metrics = pd.read_csv(ROOT / archive / "metrics.csv", float_precision="round_trip")
    ledger = pd.read_csv(ROOT / archive / "alerts.csv.gz", float_precision="round_trip")
    ledger = ledger.loc[ledger.model == "tcn"].copy()
    ledger["bin_start"] = local_times(pd.Index(ledger.bin_start))
    ledger["issued_at"] = local_times(pd.Index(ledger.issued_at))
    any_hit = lag > 0
    t, c = np.where(any_hit)
    n_events = len(
        np.unique((t + lag[t, c].astype(np.int64)) * len(scores.columns) + c)
    )
    coverage = (
        pd.DataFrame(lag >= 0, index=scores.index)
        .groupby(scores.index.normalize())
        .any()
    )
    grid_days = int(coverage.to_numpy().sum())
    output = []
    for _, archived in metrics.loc[metrics.model == "tcn"].iterrows():
        group = ledger.loc[ledger.policy == archived.policy]
        ti = scores.index.get_indexer(group.bin_start)
        ci = scores.columns.get_indexer(group.cell)
        if min(ti.min(), ci.min()) < 0 or group.duplicated(["bin_start", "cell"]).any():
            raise ValueError("Unexpected original ledger keys")
        actual = lag[ti, ci]
        outcomes = np.where(
            actual < 0, "censored", np.where(actual == 0, "false", "hit")
        )
        lead = np.where(actual > 0, (actual.astype(float) - 1) * 10, np.nan)
        if not (
            np.array_equal(outcomes, group.outcome.to_numpy())
            and np.array_equal(lead, group.lead_minutes.to_numpy(), equal_nan=True)
            and np.array_equal(scores.to_numpy()[ti, ci], group.score.to_numpy())
            and group.issued_at.eq(group.bin_start + pd.Timedelta(minutes=10)).all()
        ):
            raise ValueError(f"Raw ledger mismatch: {name} {archived.policy}")
        hits, false, censored = tuple(
            int((outcomes == k).sum()) for k in ("hit", "false", "censored")
        )
        early = int(np.sum(lead >= 20))
        calculated = dict(
            early_window_AP=record["ap"],
            early_prevalence=record["prevalence"],
            observed_onsets=onsets,
            events=n_events,
            hits=hits,
            hits_at_least_10min_before_start=int(np.sum(lead >= 10)),
            hits_at_least_20min_before_start=early,
            false_alerts=false,
            alerts_issued=len(group),
            unscorable_alerts=censored,
            grid_days=grid_days,
            evaluable_origins=record["n"],
            missed_events=n_events - hits,
            event_recall=hits / n_events,
            false_alerts_per_grid_day=false / grid_days,
            median_lead_minutes=float(np.nanmedian(lead) + 10),
            median_lead_to_onset_start_minutes=float(np.nanmedian(lead)),
            recall_at_least_20min_before_start=early / n_events,
            evaluable_grid_hours=record["n"] * 10 / 60,
        )
        if set(calculated) != set(metrics.columns) - {"model", "policy"}:
            raise ValueError("Archived metrics schema changed")
        for field, value in calculated.items():
            original = float(archived[field])
            delta = abs(value - original)
            if not np.isclose(value, original, rtol=0, atol=1e-12, equal_nan=True):
                raise ValueError(
                    f"Metric check failed for {name}/{archived.policy}/{field}: {delta}"
                )
            output.append(
                dict(
                    period=name,
                    policy=archived.policy,
                    metric=field,
                    computed=value,
                    archived=original,
                    abs_error=delta,
                )
            )
    return output


def relative_score_band(period, scores, lag, low_history, threshold):
    """Count windows before cooldown or quota; the historical Q90 uses observable low bins."""
    below_n = early_n = no_onset_n = above_n = 0
    dates = scores.index.normalize()
    for day in dates.unique():
        before = (low_history.index >= day - pd.DateOffset(days=7)) & (
            low_history.index < day
        )
        window = low_history.loc[before]
        if len(window) != 7 * 144 or window.index[-1] + pd.Timedelta(minutes=10) != day:
            raise ValueError("Incomplete seven-day reference")
        q90 = np.nanquantile(window.to_numpy(), 0.90, axis=0)
        if not np.isfinite(q90).all():
            raise ValueError("No observable reference values for a target cell")
        today = dates == day
        values, labels = scores.to_numpy()[today], lag[today]
        high_relative = (labels >= 0) & (values >= q90)
        band = high_relative & (values < threshold)
        below_n += int(band.sum())
        early_n += int((band & (labels >= 3)).sum())
        no_onset_n += int((band & (labels == 0)).sum())
        above_n += int((high_relative & (values >= threshold)).sum())
    return dict(
        period=period,
        relative_q90_below_fixed=below_n,
        early_positives=early_n,
        no_upcrossing_in_six=no_onset_n,
        relative_q90_at_or_above_fixed=above_n,
    )


def main(output):
    levels, threshold = archive_inputs()
    samples, summaries, distributions, bins, checks = {}, [], [], [], []
    edges = np.linspace(0, 1, 51)
    history_parts, bands = [], []
    for period in PERIODS:
        panel, scores, _ = load_period(period, levels)
        lag, onsets = label_origins(panel, levels)
        usable = lag >= 0
        s = scores.to_numpy()[usable]
        label = lag[usable] >= 3
        samples[period] = label, s
        prevalence = label.mean()
        item = dict(
            period=period,
            n=len(s),
            positive_n=int(label.sum()),
            negative_n=int((~label).sum()),
            prevalence=prevalence,
            ap=average_precision_score(label, s),
            roc_auc=roc_auc_score(label, s),
            fixed_threshold=threshold,
        )
        summaries.append(item)
        history_parts.append(
            scores.where(panel.le(levels, axis=1) & np.isfinite(panel))
        )
        if period != "calibration":
            bands.append(
                relative_score_band(
                    period, scores, lag, pd.concat(history_parts), threshold
                )
            )
            checks.extend(check_archived_metrics(period, scores, lag, onsets, item))
        for group, values in (
            ("all", s),
            ("positive", s[label]),
            ("negative", s[~label]),
        ):
            quantiles = np.percentile(values, QUANTILES)
            over = int(np.sum(values >= threshold))
            distributions.append(
                dict(
                    period=period,
                    label_group=group,
                    n=len(values),
                    mean=values.mean(),
                    **dict(zip([f"q{q:02d}" for q in QUANTILES], quantiles)),
                    n_at_threshold=over,
                    fraction_at_threshold=over / len(values),
                )
            )
            counts, _ = np.histogram(values, edges)
            if counts.sum() != len(values):
                raise ValueError("Binned score count mismatch")
            for l, r, count, cum in zip(edges[:-1], edges[1:], counts, counts.cumsum()):
                bins.append(
                    dict(
                        period=period,
                        label_group=group,
                        bin_left=l,
                        bin_right=r,
                        count=count,
                        n_group=len(values),
                        share=count / len(values),
                        cumulative_share=cum / len(values),
                    )
                )
    reference = samples["selection"][0].mean()
    for summary in summaries:
        label, score = samples[summary["period"]]
        prevalence = summary["prevalence"]
        weights = np.where(
            label, reference / prevalence, (1 - reference) / (1 - prevalence)
        )
        summary["selection_prevalence"] = reference
        summary["ap_at_selection_prevalence"] = average_precision_score(
            label, score, sample_weight=weights
        )
    output.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("period", summaries),
        ("distribution", distributions),
        ("bins", bins),
        ("archive_checks", checks),
        ("relative_band", bands),
    ):
        pd.DataFrame(values).to_csv(
            output / f"scores_{name}.csv", index=False, float_format="%.17g"
        )
    print(pd.DataFrame(summaries).to_string(index=False))
    print(
        f"Validated {len(checks)} archived numerical fields across five TCN policy rows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output)
