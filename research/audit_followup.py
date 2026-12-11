"""Reconstruct four frozen forward-test ledgers from scores and observations.

Run `python audit_followup.py` for Dec 3–23, or add `--final-week` for Dec 24–31.
No production inference, label, alarm, or evaluation routines are imported.
Dates use Europe/Rome. Each test interval starts with an empty alert ledger.
"""

import argparse
from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
TZ = "Europe/Rome"
MINUTES = 10
HORIZON = 6


def dates(values):
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_convert(TZ)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def read_panel(levels, start, end, folders):
    pieces = []
    hashes = {}
    for folder in folders:
        file = folder / "activity.csv.gz"
        digest = fingerprint(file)
        assert (
            digest == json.loads((folder / "manifest.json").read_text())["panel_sha256"]
        )
        hashes[str(file.relative_to(ROOT))] = digest
        part = pd.read_csv(file, index_col=0)
        part.index = dates(part.index)
        part.columns = part.columns.astype(int)
        pieces.append(part.loc[:, levels.index])
    panel = pd.concat(pieces)
    expected = pd.date_range("2013-11-01", end, tz=TZ, freq="10min", inclusive="left")
    assert panel.index.equals(expected) and len(levels) == 24
    train = panel[panel.index < pd.Timestamp("2013-11-17", tz=TZ)]
    np.testing.assert_allclose(train.quantile(0.95), levels, rtol=2e-14, atol=0)
    return panel[panel.index >= pd.Timestamp(start, tz=TZ)], hashes


def enumerate_outcomes(x, limits, day):
    """The first high bin after a completely observed low origin defines a target."""
    first = {}  # absent: unscorable; None: true negative; integer: first high row
    events, observed, exposure = set(), Counter(), set()
    for col, limit in enumerate(limits):
        for t, v in enumerate(x[:, col]):
            if not np.isfinite(v):
                continue
            if v > limit:
                if t and np.isfinite(x[t - 1, col]) and x[t - 1, col] <= limit:
                    observed[day[t]] += 1
                continue
            window = x[t + 1 : t + 1 + HORIZON, col]
            if len(window) != HORIZON or not np.isfinite(window).all():
                continue
            hit = next(
                (t + k for k, value in enumerate(window, 1) if value > limit), None
            )
            first[t, col] = hit
            if hit is not None:
                events.add((hit, col))
            exposure.add((day[t], col))
    return first, events, observed, exposure


def replay(panel, levels, scores, thresholds, guarded):
    """Update pending reservations only using windows that have fully matured."""
    dates_local = panel.index.date
    cell_ids = panel.columns.to_list()
    x = panel.to_numpy()
    calls = {}
    pending = deque()
    used = Counter()
    available_at = dict.fromkeys(cell_ids, 0)
    denied = 0
    max_booked = 0
    for t, day in enumerate(dates_local):
        while pending and pending[0][0] == t:
            _, origin, c, issue_day = pending.popleft()
            window = x[origin + 1 : t + 1, c]
            if np.isfinite(window).all() and any(value > levels[c] for value in window):
                used[issue_day] -= 1
            assert 0 <= used[issue_day] <= 12
        ranking = []
        for c, cell in enumerate(cell_ids):
            p = scores[t, c]
            if (
                np.isfinite(x[t, c])
                and x[t, c] <= levels[c]
                and t >= available_at[cell]
                and p >= thresholds[day]
            ):
                ranking.append((-p, cell, c))
        for neg_score, cell, c in sorted(ranking):
            if guarded and used[day] >= 12:
                denied += 1
                continue
            available_at[cell] = t + HORIZON
            calls[t, c] = -neg_score
            if guarded:
                used[day] += 1
                max_booked = max(max_booked, used[day])
                pending.append((t + HORIZON, t, c, day))
    return calls, {
        "denied_candidate_bins": denied,
        "maximum_occupied_slots": max_booked if guarded else None,
    }


def early_window_scores(first, predictions):
    """Stepwise average precision, advancing across all equal scores at once."""
    rows = [
        (predictions[t, c], onset is not None and onset >= t + 3)
        for (t, c), onset in first.items()
    ]
    groups = pd.DataFrame(rows, columns=["p", "early"]).groupby("p", sort=True).early
    ranked = groups.agg(["size", "sum"]).sort_index(ascending=False)
    positive = int(ranked["sum"].sum())
    precision = ranked["sum"].cumsum() / ranked["size"].cumsum()
    return (
        float((precision * ranked["sum"]).sum() / positive) if positive else 0.0,
        positive / len(rows),
    )


def compare(
    panel,
    outcomes,
    scores,
    thresholds,
    recorded,
    summaries,
    published_days,
    model,
    policy,
):
    values, limits = scores
    first, events, observed, exposure = outcomes
    index = panel.index
    day = index.date
    ids = panel.columns
    thresholds = thresholds.set_index("date").threshold.to_dict()
    assert set(thresholds) == set(day) and not any(
        np.isnan(v) for v in thresholds.values()
    )
    calls, quota = replay(panel, limits, values, thresholds, policy == "guarded")
    tagged = recorded.set_index(["bin_start", "cell"], verify_integrity=True)
    assert set(tagged.index) == {(index[t], ids[c]) for t, c in calls}, (
        model,
        policy,
        "alarm identities",
    )
    per_day = {d: Counter() for d in sorted(set(day))}
    for d, n in observed.items():
        per_day[d]["observed_onsets"] = n
    for d, _ in exposure:
        per_day[d]["grid_days"] += 1
    for t, _ in first:
        per_day[day[t]]["evaluable_origins"] += 1
    for t, _ in events:
        per_day[day[t]]["events"] += 1
    registered_hits = set()
    leads = []
    for (t, c), score in calls.items():
        record = tagged.loc[(index[t], ids[c]), :]
        assert (
            record.issued_at == index[t] + pd.Timedelta(minutes=MINUTES)
            and record.score == score
        )
        current = per_day[day[t]]
        current["alerts_issued"] += 1
        onset = first.get((t, c))
        if onset is None:
            scored = (t, c) in first
            assert record.outcome == ("false" if scored else "censored")
            assert pd.isna(record.onset_at) and pd.isna(record.lead_minutes)
            current["false_alerts" if scored else "unscorable_alerts"] += 1
        else:
            key = (onset, c)
            assert key not in registered_hits and key in events
            registered_hits.add(key)
            lead = int((index[onset] - record.issued_at).total_seconds() / 60)
            assert (record.outcome, record.onset_at, record.lead_minutes) == (
                "hit",
                index[onset],
                lead,
            )
            leads.append(lead)
            onset_day = per_day[day[onset]]
            onset_day["hits"] += 1
            for cutoff in (10, 20):
                onset_day[f"hits_at_least_{cutoff}min_before_start"] += int(
                    lead >= cutoff
                )
    maximum_false = max(counts["false_alerts"] for counts in per_day.values())
    if policy == "guarded":
        assert maximum_false <= 12
    assert set(published_days.date) == set(per_day) and len(published_days) == len(
        per_day
    )
    total = Counter()
    columns = set(published_days) - {"model", "policy", "date"}
    for row in published_days.itertuples(index=False):
        counts = per_day[row.date]
        for metric in columns:
            assert getattr(row, metric) == counts[metric], (
                row.date,
                model,
                policy,
                metric,
            )
        total.update(counts)
    metrics = {c: total[c] for c in sorted(columns)}
    median_lead = float(np.median(leads)) if leads else np.nan
    metrics.update(
        missed_events=len(events) - len(registered_hits),
        event_recall=len(registered_hits) / len(events),
        false_alerts_per_grid_day=total["false_alerts"] / len(exposure),
        median_lead_to_onset_start_minutes=median_lead,
        median_lead_minutes=median_lead + MINUTES,
        recall_at_least_20min_before_start=total["hits_at_least_20min_before_start"]
        / len(events),
        evaluable_grid_hours=len(first) * MINUTES / 60,
    )
    for key, value in metrics.items():
        np.testing.assert_allclose(
            value, summaries.iloc[0][key], rtol=1e-13, atol=1e-13, err_msg=key
        )
        if not np.isfinite(value):
            metrics[key] = None
    return dict(
        model=model,
        policy=policy,
        daily_false_max=maximum_false,
        days_above_12_false=sum(
            counts["false_alerts"] > 12 for counts in per_day.values()
        ),
        daily_rows_verified=len(per_day),
        ledger_rows_verified=len(calls),
        **quota,
        **metrics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-week", action="store_true")
    final_week = parser.parse_args().final_week
    panel_dirs = [ROOT / "data", ROOT / "data/extension"]
    if final_week:
        start, end = "2013-12-24", "2014-01-01"
        output = ROOT / "final_week"
        policies = [(m, p) for m in ("tcn", "calendar") for p in ("fixed", "guarded")]
        panel_dirs.append(ROOT / "data/final_week")
    else:
        start, end = "2013-12-03", "2013-12-24"
        output = ROOT / "followup"
        policies = [
            ("tree_early", "guarded"),
            ("calendar", "guarded"),
            ("tree_early", "adaptive"),
            ("tree_early", "fixed"),
        ]
    levels_path = ROOT / "results/event_thresholds.csv"
    levels = pd.read_csv(
        levels_path, index_col=0, float_precision="round_trip"
    ).train_p95
    panel, hashes = read_panel(levels, start, end, panel_dirs)
    first, events, observed, exposure = enumerate_outcomes(
        panel.to_numpy(), levels.to_numpy(), panel.index.date
    )
    scores = pd.read_csv(output / "scores.csv.gz", float_precision="round_trip")
    scores["time"] = dates(scores.time)
    scores = scores.set_index(["time", "cell"], verify_integrity=True)
    sched = pd.read_csv(output / "thresholds.csv", float_precision="round_trip")
    ledger = pd.read_csv(output / "alerts.csv.gz", float_precision="round_trip")
    summaries = pd.read_csv(output / "metrics.csv")
    daily = pd.read_csv(output / "daily.csv")
    for frame in (daily, sched):
        frame["date"] = dates(frame.date).date
    sched["fit_end_exclusive"] = dates(sched.fit_end_exclusive).date
    sched["fit_start"] = dates(sched.fit_start).date
    assert (sched.fit_end_exclusive <= sched.date).all()
    for field in ["bin_start", "issued_at", "onset_at"]:
        ledger[field] = dates(ledger[field])

    def select(frame, m, p):
        return frame[(frame.model == m) & (frame.policy == p)]

    records = []
    paths = [
        levels_path,
        *(
            output / f
            for f in [
                "scores.csv.gz",
                "thresholds.csv",
                "alerts.csv.gz",
                "metrics.csv",
                "daily.csv",
            ]
        ),
    ]
    if final_week:
        calibration_file = ROOT / "followup/thresholds.csv"
        frozen = pd.read_csv(calibration_file, float_precision="round_trip")
        paths.append(calibration_file)
        expected_rows = pd.MultiIndex.from_product(
            [panel.index, sorted(panel.columns)], names=["time", "cell"]
        )
        assert scores.index.sort_values().equals(expected_rows)
    for model, policy in policies:
        pred = scores[model].unstack("cell").loc[panel.index, panel.columns].to_numpy()
        assert np.isfinite(pred).all()
        spans = select(sched, model, policy)
        if not final_week and policy in {"adaptive", "guarded"}:
            assert all(
                lo + pd.Timedelta(days=7) == hi == d
                for lo, hi, d in zip(
                    spans.fit_start, spans.fit_end_exclusive, spans.date
                )
            )
            adaptive = select(sched, model, "adaptive").set_index("date").threshold
            assert (
                spans.set_index("date")
                .threshold.sort_index()
                .equals(adaptive.sort_index())
            )
        else:
            assert spans.threshold.nunique() == 1
            assert set(spans.fit_start) == {pd.Timestamp("2013-11-25").date()}
            assert set(spans.fit_end_exclusive) == {pd.Timestamp("2013-12-03").date()}
            if final_week:
                reference = select(frozen, model, "fixed")
                assert reference.threshold.nunique() == 1
                assert (spans.threshold == reference.threshold.iloc[0]).all()
                assert (spans.budget == 0.5).all() and (reference.budget == 0.5).all()
        summary = select(summaries, model, policy)
        assert len(summary) == 1 and len(spans) == len(set(panel.index.date))
        result = compare(
            panel,
            (first, events, observed, exposure),
            (pred, levels.to_numpy()),
            spans,
            select(ledger, model, policy),
            summary,
            select(daily, model, policy),
            model,
            policy,
        )
        if final_week and "early_window_AP" in summary:
            average_precision, prevalence = early_window_scores(first, pred)
            for field, expected in [
                ("early_window_AP", average_precision),
                ("early_prevalence", prevalence),
            ]:
                if field in summary:
                    np.testing.assert_allclose(
                        summary.iloc[0][field], expected, rtol=1e-13
                    )
                    result[field] = expected
        records.append(result)
    for path in paths:
        hashes[str(path.relative_to(ROOT))] = fingerprint(path)
    early_opportunities = {
        (onset, cell)
        for (t, cell), onset in first.items()
        if onset is not None and (onset - t - 1) * MINUTES >= 20
    }
    out = dict(
        verified=True,
        timezone=TZ,
        test_start=start,
        test_end_exclusive=end,
        cells=len(levels),
        days=len(set(panel.index.date)),
        reachable_events=len(events),
        individually_reachable_20min_events=len(early_opportunities),
        sha256=hashes,
        comparisons=records,
    )
    with (output / "audit.json").open("w") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        json.dumps(
            [
                {
                    k: r[k]
                    for k in [
                        "model",
                        "policy",
                        "events",
                        "hits_at_least_20min_before_start",
                        "false_alerts",
                        "daily_false_max",
                        "ledger_rows_verified",
                    ]
                }
                for r in records
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
