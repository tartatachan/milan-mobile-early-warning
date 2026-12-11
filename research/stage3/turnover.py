"""Post hoc event turnover for three decisions on identical frozen scores.

All times are local. A legal early origin is observed low, has a fully observed
six-bin future inside the fold, and reaches this peak first with >=20 min lead.
At least one score crossing takes precedence over other below-threshold windows.
At each crossing, cooldown is tested before fleet-wide quota. Different legal
windows can encounter different gates; mixed counts that event once. These
labels describe the observed history, not the effect of removing a gate.
"""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from audit_followup import dates, enumerate_outcomes
from stage2 import study
from stage2.eval_stage2 import digest

OUT = ROOT / "stage3/results"
ARMS = {"fixed": "v2_fixed", "quantile": "v3_quantile", "feedback": "v3_feedback"}
MISS = ("below_threshold", "cooldown", "quota", "mixed")
H = 6


def score_frame(fold, partition, index, cells, expected_digest):
    with np.load(study.OUT / fold / f"tcn_near_hazard_{partition}.npz") as archived:
        ix = pd.to_datetime(archived["utc_seconds"], unit="s", utc=True).tz_convert(
            study.TZ
        )
        score = pd.DataFrame(
            archived["scores"], index=ix, columns=archived["cells"]
        ).loc[index, cells]
    assert digest(score) == expected_digest
    return score


def reconstruct(activity, scores, levels, hourly, ledger, first):
    """Verify the complete archived decisions before interpreting discordance."""
    times, cells = activity.index, activity.columns
    values, prob = activity.to_numpy(), scores.to_numpy()
    low = np.isfinite(values) & (values <= levels.to_numpy())
    threshold = (
        hourly.set_index("time", verify_integrity=True)
        .threshold.reindex(times.floor("h"))
        .to_numpy()
    )
    assert not np.isnan(threshold).any()
    booked = {
        (times.get_loc(r.bin_start), cells.get_loc(r.cell)): r
        for r in ledger.itertuples(index=False)
    }
    assert len(booked) == len(ledger)
    gates = {}
    all_issues = set()
    cooldown_end = np.zeros(len(cells), dtype=int)
    occupied = Counter()
    expiry = defaultdict(list)
    charge_days = times.normalize()
    early, any_hit = {}, {}
    for t, date in enumerate(charge_days):
        for old, cell in expiry.pop(t, []):
            obs = values[old + 1 : t + 1, cell]
            if np.isfinite(obs).all() and (obs > levels.iloc[cell]).any():
                occupied[charge_days[old]] -= 1
        qualified = np.flatnonzero(low[t] & (prob[t] >= threshold[t]))
        for c in sorted(qualified, key=lambda c: (-prob[t, c], cells[c])):
            key = (t, c)
            if cooldown_end[c] > t:
                gates[key] = "cooldown"
            elif occupied[date] == 12:
                gates[key] = "quota"
            else:
                gates[key] = "issued"
                all_issues.add(key)
                rec = booked[key]
                assert rec.score == prob[key] and rec.issued_at == times[
                    t
                ] + pd.Timedelta(minutes=10)
                cooldown_end[c] = t + H
                occupied[date] += 1
                expiry[t + H].append(key)
                if key not in first:
                    assert rec.outcome == "censored"
                elif first[key] is None:
                    assert rec.outcome == "false"
                else:
                    onset = first[key]
                    lead = (onset - t - 1) * 10
                    assert (
                        rec.outcome == "hit"
                        and rec.onset_at == times[onset]
                        and rec.lead_minutes == lead
                    )
                    assert (onset, c) not in any_hit
                    any_hit[onset, c] = t
                    if lead >= 20:
                        early[onset, c] = t
    assert all_issues == set(booked)
    return gates, threshold, early, any_hit


def describe_arm(event, legal, prob, replay):
    onset, c = event
    gates, threshold, early, any_hit = replay
    outcomes = [gates.get((t, c), "below_threshold") for t in legal]
    crossing = [g for g in outcomes if g != "below_threshold"]
    if event in early:
        reason = "early_hit"
        assert crossing.count("issued") == 1
    elif not legal:
        reason = "no_legal_early_window"
    elif not crossing:
        reason = "below_threshold"
    else:
        assert not set(crossing) - {"quota", "cooldown"}
        reason = crossing[0] if len(set(crossing)) == 1 else "mixed"
    matched = any_hit.get(event)
    return dict(
        early_hit=event in early,
        hit_lead_minutes=(onset - matched - 1) * 10 if matched is not None else None,
        reason=reason,
        above_windows=len(crossing),
        cooldown_windows=outcomes.count("cooldown"),
        quota_windows=outcomes.count("quota"),
        gates="|".join(outcomes),
        thresholds="|".join(format(threshold[t], ".17g") for t in legal),
        max_score_margin=max((prob[t, c] - threshold[t] for t in legal), default=None),
    )


def summarize(scope, events):
    rows = []
    for a, b in combinations(ARMS, 2):
        A, B = events[a + "_early_hit"], events[b + "_early_hit"]
        a_only, b_only = A & ~B, ~A & B
        row = dict(
            scope=scope,
            arm_a=ARMS[a],
            arm_b=ARMS[b],
            events=len(events),
            a_early=int(A.sum()),
            b_early=int(B.sum()),
            both=int((A & B).sum()),
            a_only=int(a_only.sum()),
            b_only=int(b_only.sum()),
            neither=int((~A & ~B).sum()),
            all_three=int(
                events[[arm + "_early_hit" for arm in ARMS]].all(axis=1).sum()
            ),
        )
        for mask, missed, prefix in [(a_only, b, "a_only"), (b_only, a, "b_only")]:
            reasons = events.loc[mask, missed + "_reason"].value_counts()
            assert set(reasons.index) <= set(MISS)
            for reason in MISS:
                row[prefix + "_" + reason] = int(reasons.get(reason, 0))
            assert sum(row[prefix + "_" + r] for r in MISS) == row[prefix]
        assert (
            row["a_early"] == row["both"] + row["a_only"]
            and row["b_early"] == row["both"] + row["b_only"]
        )
        rows.append(row)
    return rows


def main():
    levels = study.cutoffs()
    full = study.panel(include_holiday=True).loc[:, levels.index]
    events_table, count_table = [], []
    for group, folds in [
        ("development", ["fold1", "fold2", "fold3"]),
        ("stress", ["holiday"]),
    ]:
        ledger = pd.read_csv(
            OUT / group / "alerts.csv.gz", float_precision="round_trip"
        )
        for key in ["bin_start", "issued_at", "onset_at"]:
            ledger[key] = dates(ledger[key])
        hourly = pd.read_csv(
            OUT / group / "thresholds.csv", float_precision="round_trip"
        )
        hourly["time"] = dates(hourly.time)
        metrics = pd.read_csv(OUT / group / "metrics.csv").set_index(["scope", "arm"])
        hashes = (
            pd.read_csv(study.OUT / group / "thresholds.csv")
            .query("model == 'tcn_near_hazard'")
            .set_index("fold")
        )
        group_events = []
        for fold in folds:
            _, start, end = map(study.timestamp, study.FOLDS[fold])
            activity = full[(full.index >= start) & (full.index < end)]
            times = activity.index
            partition = "dev" if group == "development" else "stress"
            scores = score_frame(
                fold,
                partition,
                times,
                levels.index,
                hashes.loc[fold, "test_probability_sha256"],
            )
            prob = scores.to_numpy()
            first, events, _, _ = enumerate_outcomes(
                activity.to_numpy(), levels.to_numpy(), times.date
            )
            eligible = defaultdict(list)
            for (t, c), onset in first.items():
                if onset is not None and onset >= t + 3:
                    eligible[onset, c].append(t)
            replay = {}
            for short, name in ARMS.items():

                def take(table):
                    return table[(table.fold == fold) & (table.arm == name)]

                replay[short] = reconstruct(
                    activity, scores, levels, take(hourly), take(ledger), first
                )
                archived = metrics.loc[(fold, name)]
                assert (
                    len(replay[short][2]) == archived.early_hits
                    and len(events) == archived.events
                )
            rows = []
            for key in sorted(events):
                onset, c = key
                legal = sorted(eligible[key])
                row = dict(
                    period=group,
                    fold=fold,
                    cell=levels.index[c],
                    onset_at=times[onset],
                    legal_early_windows=len(legal),
                    early_origin_bins="|".join(times[t].isoformat() for t in legal),
                    early_scores="|".join(format(prob[t, c], ".17g") for t in legal),
                )
                for short in ARMS:
                    fields = describe_arm(key, legal, prob, replay[short])
                    row.update({short + "_" + k: v for k, v in fields.items()})
                rows.append(row)
            frame = pd.DataFrame(rows)
            assert not frame.duplicated(["fold", "cell", "onset_at"]).any()
            group_events.append(frame)
            count_table.extend(summarize(fold, frame))
        combined = pd.concat(group_events, ignore_index=True)
        if len(folds) > 1:
            count_table.extend(summarize("pooled_oof", combined))
        events_table.append(combined)
    pd.concat(events_table, ignore_index=True).to_csv(
        OUT / "event_turnover.csv", index=False, float_format="%.17g"
    )
    report = pd.DataFrame(count_table)
    report.to_csv(OUT / "turnover_counts.csv", index=False)
    print(report[report.scope.isin(["pooled_oof", "holiday"])].to_string(index=False))


if __name__ == "__main__":
    main()
