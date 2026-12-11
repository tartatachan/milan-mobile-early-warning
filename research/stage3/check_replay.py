"""Reconstruct hourly decisions from observed activity and saved probabilities."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "stage3/results"
TZ = "Europe/Rome"
FOLDS = {
    "fold1": ("2013-11-25", "2013-12-03", "2013-12-10"),
    "fold2": ("2013-12-03", "2013-12-10", "2013-12-17"),
    "fold3": ("2013-12-10", "2013-12-17", "2013-12-24"),
    "holiday": ("2013-12-17", "2013-12-24", "2014-01-01"),
}
ARM = {
    "v2_fixed": ("hazard", "fixed"),
    "v3_quantile": ("hazard", "quantile"),
    "v3_feedback": ("hazard", "feedback"),
    "rolling_calendar": ("calendar", "fixed"),
    "calendar_feedback": ("calendar", "feedback"),
    "v0_fixed": ("old_tcn", "fixed"),
    "calendar_fixed": ("old_calendar", "fixed"),
}


def csv(path, **kw):
    return pd.read_csv(path, float_precision="round_trip", **kw)


def restore(scope):
    lock = json.loads((RESULTS / "freeze.json").read_text())
    if scope == "stress":
        for name, expected in lock["holiday_expected_sha256"].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
    levels = csv(ROOT / "results/event_thresholds.csv").set_index("cell").train_p95
    dirs = ["data", "data/extension"] + (
        ["data/final_week"] if scope == "stress" else []
    )
    parts = []
    for folder in dirs:
        panel = csv(ROOT / folder / "activity.csv.gz", index_col=0)
        panel.index = pd.to_datetime(panel.index, utc=True).tz_convert(TZ)
        panel.columns = panel.columns.astype(int)
        parts.append(panel[levels.index])
    orig = ["followup"] + (["final_week"] if scope == "stress" else [])
    old = pd.concat(
        [
            csv(ROOT / f / "scores.csv.gz", usecols=["time", "cell", "tcn", "calendar"])
            for f in orig
        ],
        ignore_index=True,
    )
    old.time = pd.to_datetime(old.time, utc=True).dt.tz_convert(TZ)
    old = old.set_index(["time", "cell"], verify_integrity=True)
    thresholds = csv(ROOT / "followup/thresholds.csv").query("policy=='fixed'")
    old_thresholds = thresholds.groupby("model").threshold.first()
    assert (thresholds.groupby("model").threshold.nunique() == 1).all()
    static = json.loads((ROOT / "stage2/results/freeze.json").read_text())[
        "threshold_float_hex"
    ]
    return pd.concat(parts, verify_integrity=True), levels, old, old_thresholds, static


def forecast_scores(fold, index, cells, old):
    dirpath = ROOT / "stage2/results" / fold
    sources = {
        "hazard": ("tcn_near_hazard", "scores"),
        "calendar": ("tree", "calendar"),
    }
    output = {}
    for name, (file, key) in sources.items():
        chunks = []
        ticks = []
        for period in ["dev", "stress"] if fold == "holiday" else ["dev"]:
            with np.load(dirpath / f"{file}_{period}.npz") as f:
                np.testing.assert_array_equal(f["cells"], cells)
                ticks.append(f["utc_seconds"])
                chunks.append(f[key].astype(float))
        np.testing.assert_array_equal(np.concatenate(ticks), index.as_unit("s").asi8)
        output[name] = np.concatenate(chunks)
    for name in ("tcn", "calendar"):
        output["old_" + name] = old[name].unstack("cell").loc[index, cells].to_numpy()
    return output


def outcome_windows(x, cut):
    """Each origin's six observed future bins determine its first crossing."""
    low = np.isfinite(x) & (x <= cut)
    rolling = np.lib.stride_tricks.sliding_window_view(x, 7, axis=0)
    finite = np.isfinite(rolling).all(axis=-1)
    valid = np.zeros(x.shape, dtype=bool)
    valid[:-6] = finite & low[:-6]
    future_high = rolling[:, :, 1:] > cut[None, :, None]
    lead = np.zeros(x.shape, dtype=np.int16)
    lead[:-6] = np.where(
        future_high.any(axis=-1) & valid[:-6], future_high.argmax(axis=-1) + 1, 0
    )
    return low, valid, lead


def assert_float(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-13, equal_nan=True)


def reconstruct(
    index, cells, scores, low, valid, lead, start, frozen, mode, schedule, alerts, daily
):
    """At each hour draw only from j+6<i. Daily exposure matures at the same clock."""
    first = index.get_loc(start)
    neg = valid & (lead == 0)
    pre = scores[: first - 6][neg[: first - 6]]
    p0 = np.clip((np.count_nonzero(pre >= frozen) + 0.5) / (len(pre) + 1), 0.001, 0.05)
    p = p0
    dates = index.normalize()
    cap = Counter()
    last = np.full(len(cells), -100)
    issued = np.zeros(scores.shape, dtype=bool)
    windows_checked = feedback_updates = max_used = 0
    stamps = pd.to_datetime(schedule.time, utc=True).dt.tz_convert(TZ)
    schedule = schedule.set_index(stamps, verify_integrity=True)
    assert len(schedule) == (len(index) - first) // 6
    for i in range(first, len(index)):
        day = dates[i]
        if index[i].minute == 0:
            row = schedule.loc[index[i]]
            history_indices = np.arange(max(0, i - 7 - 431), i - 6)
            history_neg = neg[history_indices]
            qualifying = history_indices[history_neg.any(axis=1)]
            last_ref = pd.NaT if not len(qualifying) else index[qualifying[-1]]
            as_read = pd.to_datetime(row.latest_ref_origin, utc=True)
            assert (pd.isna(as_read) and pd.isna(last_ref)) or last_ref == as_read
            reference = scores[history_indices][history_neg]
            assert int(row.n_reference) == len(reference)
            assert_float(row.p0, p0)
            if mode == "feedback" and day > start and index[i].hour == 1:
                previous = day - pd.DateOffset(days=1)
                cohort = np.flatnonzero(
                    (dates == previous) & (np.arange(len(index)) >= first)
                )
                assert len(cohort) == 144 and cohort[-1] + 6 < i
                nfalse = np.count_nonzero(issued[cohort] & neg[cohort])
                exposure = valid[cohort].any(axis=0).sum()
                assert pd.Timestamp(row.feedback_day) == previous
                assert (
                    nfalse == row.feedback_false and exposure == row.feedback_grid_days
                )
                if exposure:
                    p = np.clip(
                        p * np.exp(0.5 * (0.4 - nfalse / exposure) / 0.4),
                        max(0.001, p0 / 4),
                        min(0.05, p0 * 4),
                    )
                feedback_updates += 1
            else:
                assert (
                    pd.isna(row.feedback_day)
                    and pd.isna(row.feedback_false)
                    and pd.isna(row.feedback_grid_days)
                )
            assert_float(row["tail"], p)
            cutoff = frozen
            if len(reference) and mode != "fixed":
                # Direct order-statistic interpolation provides an independent quantile implementation.
                s = np.sort(reference)
                rank = (len(s) - 1) * (1 - p)
                n = int(np.floor(rank))
                cutoff = s[n] + (rank - n) * (s[min(n + 1, len(s) - 1)] - s[n])
            assert_float(row.threshold, cutoff)
            windows_checked += 1
        prior = i - 6
        if prior >= first:
            cap[dates[prior]] -= np.count_nonzero(issued[prior] & (lead[prior] > 0))
        candidates = np.flatnonzero(low[i] & (scores[i] >= cutoff) & (i - last >= 6))
        ranked = sorted(candidates, key=lambda j: (-scores[i, j], cells[j]))
        for col in ranked[: 12 - cap[day]]:
            issued[i, col] = True
            last[col] = i
            cap[day] += 1
        assert 0 <= cap[day] <= 12
        max_used = max(max_used, cap[day])

    t, c = np.where(issued)
    ids = set(zip(index[t], cells[c]))
    actual = set(zip(pd.to_datetime(alerts.bin_start, utc=True), alerts.cell))
    assert len(ids) == len(alerts) == len(actual) and ids == actual
    d = daily.copy()
    d.index = pd.to_datetime(d.date, utc=True).dt.tz_convert(TZ)
    valid_test = valid[first:]
    positive_t, positive_c = np.where(lead[first:] > 0)
    events = set(
        zip(first + positive_t + lead[first + positive_t, positive_c], positive_c)
    )
    for day, row in d.iterrows():
        row_idx = np.flatnonzero(dates == day)
        active = issued[row_idx]
        confirmed_false = int(np.count_nonzero(active & neg[row_idx]))
        assert confirmed_false == row.false_alerts and confirmed_false <= 12
        assert int(active.sum()) == row.alerts_issued
        assert int(np.count_nonzero(active & ~valid[row_idx])) == row.unscorable_alerts
        assert int(valid[row_idx].any(axis=0).sum()) == row.grid_days
        assert int(valid[row_idx].sum()) == row.evaluable_origins
        eligible_hits = (lead[t, c] > 0) & (dates[t + lead[t, c]] == day)
        assert eligible_hits.sum() == row.hits
        assert (
            np.count_nonzero(eligible_hits & (lead[t, c] >= 3))
            == row.hits_at_least_20min_before_start
        )
        assert sum(dates[onset] == day for onset, _ in events) == row.events
    return dict(
        schedule_rows=windows_checked,
        update_rows=feedback_updates,
        reference_clock_verified=True,
        max_reserved=int(max_used),
        alerts=len(actual),
        eligible=len(valid_test.nonzero()[0]),
        reachable_events=len(events),
        false_alerts=int(d.false_alerts.sum()),
        early_hits=int(d.hits_at_least_20min_before_start.sum()),
        grid_days=int(d.grid_days.sum()),
        peak_daily_false=int(d.false_alerts.max()),
    )


def main(scope):
    data, cuts, old, old_levels, static = restore(scope)
    out = RESULTS / scope
    h, d, a = [csv(out / f) for f in ("thresholds.csv", "daily.csv", "alerts.csv.gz")]
    summaries = []
    folds = ["holiday"] if scope == "stress" else ["fold1", "fold2", "fold3"]
    for fold in folds:
        cal, start, end = [pd.Timestamp(x, tz=TZ) for x in FOLDS[fold]]
        idx = pd.date_range(cal, end, inclusive="left", freq="10min")
        scores = forecast_scores(fold, idx, cuts.index.to_numpy(), old)
        low, valid, lead = outcome_windows(data.loc[idx].to_numpy(), cuts.to_numpy())
        frozen = {
            "hazard": float.fromhex(static[fold]["tcn_near_hazard"]),
            "calendar": float.fromhex(static[fold]["calendar"]),
            "old_tcn": old_levels["tcn"],
            "old_calendar": old_levels["calendar"],
        }
        for arm, (name, mode) in ARM.items():

            def select(tab):
                return tab.loc[tab.fold.eq(fold) & tab.arm.eq(arm)]

            audit = reconstruct(
                idx,
                cuts.index.to_numpy(),
                scores[name],
                low,
                valid,
                lead,
                start,
                frozen[name],
                mode,
                select(h),
                select(a),
                select(d),
            )
            summaries.append(dict(fold=fold, arm=arm, **audit))

    m = csv(out / "metrics.csv").set_index(["scope", "arm"], verify_integrity=True)
    counts = pd.DataFrame(summaries)
    for arm, g in counts.groupby("arm"):
        total = m.loc[("holiday" if scope == "stress" else "pooled_oof", arm)]
        assert (
            int(total.alerts),
            int(total.early_hits),
            int(total.false_alerts),
            int(total.events),
            int(total.grid_days),
        ) == (
            g.alerts.sum(),
            g.early_hits.sum(),
            g.false_alerts.sum(),
            g.reachable_events.sum(),
            g.grid_days.sum(),
        )
        assert_float(
            total.false_alerts_per_grid_day, g.false_alerts.sum() / g.grid_days.sum()
        )
        assert_float(total.early_recall, g.early_hits.sum() / g.reachable_events.sum())

    baseline_checked = []
    if scope == "stress":
        archived = (
            csv(ROOT / "final_week/metrics.csv")
            .query("policy=='guarded'")
            .set_index("model")
        )
        for arm, old_model in (("v0_fixed", "tcn"), ("calendar_fixed", "calendar")):
            new = m.loc[("holiday", arm)]
            prev = archived.loc[old_model]
            assert (
                new.early_hits,
                new.false_alerts,
                new.events,
                new.alerts,
                new.grid_days,
            ) == (
                prev.hits_at_least_20min_before_start,
                prev.false_alerts,
                prev.events,
                prev.alerts_issued,
                prev.grid_days,
            )
            assert_float(
                [new.AP, new.early_recall],
                [prev.early_window_AP, prev.recall_at_least_20min_before_start],
            )
            baseline_checked.append(arm)
    result = dict(
        scope=scope,
        verified=True,
        source="Raw activity, frozen NPZ scores and independent window/order-statistic reconstruction",
        archived_guarded_baselines=baseline_checked,
        folds=counts.to_dict("records"),
    )
    (out / "independent_controller_audit.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(
        f"{scope}: independently checked {counts.schedule_rows.sum()} hourly thresholds, "
        f"{counts.update_rows.sum()} daily updates and {counts.alerts.sum()} actual alerts across {len(counts)} runs."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=["development", "stress"], default="development")
    main(p.parse_args().scope)
