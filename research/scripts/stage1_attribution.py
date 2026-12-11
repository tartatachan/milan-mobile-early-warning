"""Trace archived TCN alert decisions and assign missed first-onsets to observable conditions.

The retrospective event label selects origins for analysis. A trigger, cooldown,
quota, and trailing score quantile at any origin use only information then known.
A high historical rank below the fixed cutoff flags a possible scale mismatch,
not the number of alerts a different policy would successfully recover.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import audit_followup as audit
from budget_guard import issue_alerts

HORIZON = 6
TEN_MIN = pd.Timedelta(minutes=10)
QS = (85, 90, 95)
REASONS = (
    "early_hit",
    "no_legal_early_window",
    "blocked_cooldown",
    "blocked_quota",
    "blocked_cooldown_and_quota",
    "blocked_mixed_chronology",
    "threshold_drift_candidate",
    "ranking_low",
)
PERIODS = {
    "dec03_23": ("followup", "2013-12-03", "2013-12-24"),
    "dec24_31": ("final_week", "2013-12-24", "2014-01-01"),
}
DEFAULT_OUTPUT = ROOT.parent / "local-results/stage1"


@dataclass
class Inputs:
    panel: pd.DataFrame
    score: pd.DataFrame
    levels: pd.Series
    histories: dict
    reference: dict


def load_inputs():
    levels = pd.read_csv(
        ROOT / "results/event_thresholds.csv", index_col=0, float_precision="round_trip"
    ).train_p95
    folders = [ROOT / "data", ROOT / "data/extension", ROOT / "data/final_week"]
    panel, _ = audit.read_panel(levels, "2013-11-25", "2014-01-01", folders)
    forecasts, references = [], {}
    for period, (archive, _, _) in PERIODS.items():
        path = ROOT / archive
        s = pd.read_csv(
            path / "scores.csv.gz",
            usecols=["time", "cell", "tcn"],
            float_precision="round_trip",
        )
        s["time"] = audit.dates(s.time)
        forecasts.append(
            s.pivot(index="time", columns="cell", values="tcn").reindex(
                columns=levels.index
            )
        )
        thresholds = pd.read_csv(path / "thresholds.csv", float_precision="round_trip")
        thresholds = thresholds[thresholds.model == "tcn"].copy()
        thresholds["date"] = audit.dates(thresholds.date)
        alerts = pd.read_csv(path / "alerts.csv.gz", float_precision="round_trip")
        alerts = alerts[alerts.model == "tcn"].copy()
        for col in ["bin_start", "issued_at", "onset_at"]:
            alerts[col] = audit.dates(alerts[col])
        metrics = pd.read_csv(path / "metrics.csv").query("model == 'tcn'")
        references[period] = (thresholds, alerts, metrics)
    scores = pd.concat(forecasts)
    assert scores.index.equals(panel.index) and np.isfinite(scores).all().all()
    fixed = [
        x[0].loc[x[0].policy == "fixed", "threshold"].unique()
        for x in references.values()
    ]
    assert all(len(x) == 1 and x[0] == fixed[0][0] for x in fixed)
    eligible_scores = scores.where(panel.le(levels, axis=1) & np.isfinite(panel))
    histories = {}
    for day in pd.date_range("2013-12-03", "2013-12-31", tz=audit.TZ, freq="D"):
        left = day - pd.DateOffset(days=7)
        window = eligible_scores.loc[
            (eligible_scores.index >= left) & (eligible_scores.index < day)
        ]
        assert len(window) == 7 * 144 and window.index[-1] + TEN_MIN == day
        for cell in levels.index:
            sample = np.sort(window[cell].dropna().to_numpy())
            if not len(sample):
                raise ValueError(f"No observable low origins for {cell} before {day}")
            histories[(day, cell)] = (sample, *np.quantile(sample, np.array(QS) / 100))
    return Inputs(panel, scores, levels, histories, references)


def trace_decisions(panel, score, levels, limit_by_day, guarded):
    """Expose both gates for any threshold-qualified origin, including ties.

    For a cooling cell, quota_blocked asks whether one would obtain a slot
    if only that cell's cooldown were lifted at this time. Other cells retain
    their observed eligibility. Neither gate uses the eventual alarm outcome.
    """
    x, p, lim = panel.to_numpy(), score.to_numpy(), levels.to_numpy()
    times, cells = panel.index, panel.columns.to_numpy()
    day = times.normalize()
    reservations = Counter()
    queue = deque()
    last = np.full(len(cells), -HORIZON, dtype=int)
    status = {}
    issued = np.zeros(p.shape, dtype=bool)
    for t, date in enumerate(day):
        while queue and queue[0][0] == t:
            _, origin, c = queue.popleft()
            window = x[origin + 1 : t + 1, c]
            if np.isfinite(window).all() and np.any(window > lim[c]):
                reservations[day[origin]] -= 1
        over = np.flatnonzero(
            (p[t] >= limit_by_day[date]) & np.isfinite(x[t]) & (x[t] <= lim)
        )
        places = 12 - reservations[date] if guarded else len(cells)
        assert places >= 0
        earlier_competitors = 0
        for c in sorted(over, key=lambda i: (-p[t, i], cells[i])):
            cooling = t - last[c] < HORIZON
            full = guarded and earlier_competitors >= places
            gate = (
                "cooldown_and_quota"
                if cooling and full
                else "cooldown"
                if cooling
                else "quota"
                if full
                else "issued"
            )
            status[t, c] = (
                gate,
                int(last[c]),
                places if guarded else None,
                earlier_competitors,
            )
            if not cooling:
                earlier_competitors += 1
                if not full:
                    issued[t, c] = True
                    last[c] = t
                    if guarded:
                        reservations[date] += 1
                        queue.append((t + HORIZON, t, c))
        if guarded:
            assert reservations[date] <= 12
    expected = issue_alerts(
        panel, score, levels, limit_by_day, daily_slots=12 if guarded else None
    )
    np.testing.assert_array_equal(issued, expected.to_numpy())
    return issued, status


def category(early_hit, origins, q):
    if early_hit:
        return "early_hit"
    if not origins:
        return "no_legal_early_window"
    gates = {o["gate"] for o in origins if o["crossed_fixed_cutoff"]}
    if gates:
        assert "issued" not in gates
        if len(gates) > 1:
            return "blocked_mixed_chronology"
        return "blocked_" + gates.pop()
    if any(o["score"] >= o[f"history_q{q}"] for o in origins):
        return "threshold_drift_candidate"
    return "ranking_low"


def unavailable_early_origins(values, cutoff, onset):
    """Primary failed condition per theoretical 50/40/30/20-minute origin.

    Test split support first, current observation second, complete verification
    window third, and first-onset competition last. Earlier peaks can prevent
    a warning by placing the decision bin in high activity or by being the
    first predicted crossing from a low decision bin.
    """
    causes = []
    for lag in (6, 5, 4, 3):
        t = onset - lag
        if t < 0:
            reason = "before_split"
        elif t + HORIZON >= len(values):
            reason = "horizon_beyond_split"
        elif not np.isfinite(values[t]):
            reason = "origin_missing"
        elif values[t] > cutoff:
            reason = "origin_already_high"
        elif not np.isfinite(values[t + 1 : t + 1 + HORIZON]).all():
            reason = "future_missing"
        elif np.any(values[t + 1 : onset] > cutoff):
            reason = "earlier_onset_first"
        else:
            raise AssertionError("An apparently blocked event has a legal early origin")
        causes.append(reason)
    return causes


def reconcile(inputs, period, policy, panel, score, first, issues, event_count, guards):
    thresholds, alerts, metrics = inputs.reference[period]
    archived = not policy.startswith("diagnostic")
    issued_rows = np.argwhere(issues)
    hits, false, censored, early = 0, 0, 0, 0
    if archived:
        release = "guarded" if "guarded" in policy else "fixed"
        stored = alerts[alerts.policy == release].set_index(
            ["bin_start", "cell"], verify_integrity=True
        )
        baseline = metrics[metrics.policy == release].iloc[0]
        assert len(stored) == len(issued_rows)
    for t, c in issued_rows:
        onset = first.get((t, c))
        if (t, c) not in first:
            label, lead = "censored", None
            censored += 1
        elif onset is None:
            label, lead = "false", None
            false += 1
        else:
            label, lead = "hit", (onset - t - 1) * 10
            hits += 1
            early += lead >= 20
        if archived:
            r = stored.loc[(panel.index[t], panel.columns[c]), :]
            assert (
                r.outcome == label
                and r.score == score.iat[t, c]
                and r.issued_at == panel.index[t] + TEN_MIN
            )
            if onset is not None:
                assert r.lead_minutes == lead and r.onset_at == panel.index[onset]
            else:
                assert pd.isna(r.lead_minutes) and pd.isna(r.onset_at)
    counts = dict(
        events=event_count,
        alerts_issued=len(issued_rows),
        hits=hits,
        hits_at_least_20min_before_start=int(early),
        false_alerts=false,
        unscorable_alerts=censored,
    )
    if archived:
        for key, value in counts.items():
            assert value == baseline[key], (period, policy, key, value, baseline[key])
    return dict(
        period=period,
        policy=policy,
        archived_ledger_checked=archived,
        guarded=guards,
        production_issue_mask_checked=True,
        **counts,
        missed_early=event_count - early,
        missed_any=event_count - hits,
    )


def build_attribution(inputs, period, policy):
    folder, start, end = PERIODS[period]
    times = inputs.panel.index
    mask = (times >= pd.Timestamp(start, tz=audit.TZ)) & (
        times < pd.Timestamp(end, tz=audit.TZ)
    )
    panel, scores, levels = (
        inputs.panel.loc[mask],
        inputs.score.loc[mask],
        inputs.levels,
    )
    first, events, _, _ = audit.enumerate_outcomes(
        panel.to_numpy(), levels.to_numpy(), panel.index.date
    )
    archive_policy = "guarded" if policy == "archive_guarded" else "fixed"
    guarded = "guarded" in policy
    thresholds = inputs.reference[period][0]
    daily = (
        thresholds.loc[thresholds.policy == archive_policy]
        .set_index("date")
        .threshold.sort_index()
    )
    trace, gates = trace_decisions(panel, scores, levels, daily, guarded)
    validation = reconcile(
        inputs, period, policy, panel, scores, first, trace, len(events), guarded
    )
    # The 21-day archived guard had an adaptive cutoff. Verify only its replay.
    if period == "dec03_23" and policy == "archive_guarded":
        return pd.DataFrame(), pd.DataFrame(), validation
    assert daily.nunique() == 1
    cutoff = daily.iloc[0]
    by_onset = defaultdict(list)
    for (t, c), onset in first.items():
        if onset is not None:
            by_onset[onset, c].append(t)
    rows, origins = [], []
    times, dates, cells = panel.index, panel.index.normalize(), panel.columns
    values = panel.to_numpy()
    for onset, c in sorted(events):
        cell = cells[c]
        event = dict(period=period, policy=policy, cell=cell, onset_at=times[onset])
        windows = []
        for t in sorted(by_onset[onset, c]):
            val = scores.iat[t, c]
            gate, prev, places, competing = gates.get(
                (t, c), ("below_cutoff", -1, None, None)
            )
            sample, q85, q90, q95 = inputs.histories[dates[t], cell]
            row = dict(
                **event,
                origin_bin_start=times[t],
                issued_at=times[t] + TEN_MIN,
                lead_minutes=(onset - t - 1) * 10,
                score=val,
                fixed_cutoff=cutoff,
                crossed_fixed_cutoff=val >= cutoff,
                gate=gate,
                previous_issue_bin_start=times[prev] if prev >= 0 else pd.NaT,
                slots_before_tie_break=places,
                higher_eligible_competitors=competing,
                history_n=len(sample),
                history_start=dates[t] - pd.DateOffset(days=7),
                history_end_exclusive=dates[t],
                history_q85=q85,
                history_q90=q90,
                history_q95=q95,
                history_percentile=np.searchsorted(sample, val, side="right")
                / len(sample),
            )
            windows.append(row)
        origins.extend(windows)
        legal = [o for o in windows if o["lead_minutes"] >= 20]
        matched = [o for o in windows if o["gate"] == "issued"]
        assert len(matched) <= 1
        lead = matched[0]["lead_minutes"] if matched else None
        early_hit, late_hit = (
            lead is not None and lead >= 20,
            lead is not None and lead < 20,
        )
        peak = max(legal, key=lambda o: o["score"]) if legal else {}
        relative = max(legal, key=lambda o: o["history_percentile"]) if legal else {}
        crosses = [o for o in legal if o["crossed_fixed_cutoff"]]
        result = dict(
            **event,
            fixed_cutoff=cutoff,
            early_hit=early_hit,
            late_hit=late_hit,
            matched_lead_minutes=lead,
            matched_issue=matched[0]["issued_at"] if matched else pd.NaT,
            legal_origins=len(windows),
            legal_early_origins=len(legal),
            first_legal_early_origin=legal[0]["origin_bin_start"] if legal else pd.NaT,
            last_legal_early_origin=legal[-1]["origin_bin_start"] if legal else pd.NaT,
            peak_early_score=peak.get("score"),
            peak_score_origin=peak.get("origin_bin_start"),
            peak_score_history_q90=peak.get("history_q90"),
            peak_score_history_percentile=peak.get("history_percentile"),
            max_history_percentile=relative.get("history_percentile"),
            max_percentile_origin=relative.get("origin_bin_start"),
            crossing_early_origins=len(crosses),
            blocked_early_gate_sequence="|".join(o["gate"] for o in crosses),
        )
        for q in QS:
            result[f"reason_q{q}"] = category(early_hit, legal, q)
        if not legal:
            causes = unavailable_early_origins(values[:, c], levels.iloc[c], onset)
            for lead_min, cause in zip((50, 40, 30, 20), causes):
                result[f"no_window_gate_at_{lead_min}min"] = cause
            result["no_window_cause_combination"] = "|".join(sorted(set(causes)))
        rows.append(result)
    events_df = pd.DataFrame(rows).sort_values(["onset_at", "cell"])
    events_df["example_first_in_category"] = ~events_df.duplicated("reason_q90")
    for col, candidates in [
        ("example_first_early_hit", events_df.early_hit),
        ("example_first_late_hit", events_df.late_hit),
        (
            "example_first_miss_with_opportunity",
            ~events_df.early_hit & events_df.legal_early_origins.gt(0),
        ),
    ]:
        events_df[col] = False
        if candidates.any():
            events_df.loc[events_df.index[candidates][0], col] = True
    assert events_df.early_hit.sum() == validation["hits_at_least_20min_before_start"]
    assert (events_df.early_hit | events_df.late_hit).sum() == validation["hits"]
    assert (~events_df.early_hit).sum() == validation["missed_early"]
    return events_df, pd.DataFrame(origins), validation


def main(output):
    inputs = load_inputs()
    cases = [
        ("dec03_23", "archive_fixed"),
        ("dec03_23", "diagnostic_fixed_guarded"),
        ("dec03_23", "archive_guarded"),
        ("dec24_31", "archive_guarded"),
        ("dec24_31", "archive_fixed"),
    ]
    events, origins, validation, counts = [], [], [], []
    for period, policy in cases:
        e, o, verified = build_attribution(inputs, period, policy)
        validation.append(verified)
        if not e.empty:
            events.append(e)
            origins.append(o)
            for q in QS:
                groups = e[f"reason_q{q}"].value_counts()
                assert groups.sum() == verified["events"]
                for reason in REASONS:
                    n = int(groups.get(reason, 0))
                    counts.append(
                        dict(
                            period=period,
                            policy=policy,
                            relative_quantile=q,
                            reason=reason,
                            n=n,
                            events=len(e),
                            missed_early=verified["missed_early"],
                            share_of_all_events=n / len(e),
                            share_of_missed_early=n / verified["missed_early"]
                            if reason != "early_hit"
                            else np.nan,
                        )
                    )
                assert sum(int(groups.get(reason, 0)) for reason in REASONS) == len(e)
    output.mkdir(parents=True, exist_ok=True)
    event_table = pd.concat(events, ignore_index=True)
    for tab in origins:
        for col in ("slots_before_tie_break", "higher_eligible_competitors"):
            tab[col] = tab[col].astype("Int64")
    no_early = event_table.loc[event_table.reason_q90 == "no_legal_early_window"]
    breakdown = (
        no_early.groupby(["period", "policy", "no_window_cause_combination"])
        .size()
        .rename("n")
        .reset_index()
    )
    assert breakdown.n.sum() == len(no_early)
    for key, tab in [
        ("events", event_table),
        ("origins", pd.concat(origins, ignore_index=True)),
        ("counts", pd.DataFrame(counts)),
        ("reconciliation", pd.DataFrame(validation)),
        ("opportunity", breakdown),
    ]:
        tab.to_csv(output / f"attribution_{key}.csv", index=False, float_format="%.17g")
    print(pd.DataFrame(validation).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output)
