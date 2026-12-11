"""Evaluate supplied real-time alarm decisions against six-bin first onsets."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from audit_followup import enumerate_outcomes
from budget_guard import scored_ledger
from evaluation import evaluate, make_targets
from stage2.eval_stage2 import block_weights, ranked_metrics, ratio

TZ = "Europe/Rome"
HORIZON = 6
TEN_MIN = pd.Timedelta(minutes=10)
SEED = 20261210
PRIMARY = "v3_feedback"
METRICS = ("AP", "early_hits", "early_recall", "false_alerts_per_grid_day")


@dataclass
class ArmRun:
    fold: str
    arm: str
    origins: pd.DataFrame
    daily: pd.DataFrame
    ledger: pd.DataFrame
    score_hash: str


def audit_flags(activity, levels, probabilities, flags, first, daily, ledger):
    """Reconcile every issue, allowing a refund only after the whole horizon.

    The submitted issue mask is the input. Threshold selection and the choice
    between eligible competing cells are checked in the policy replay.
    """
    x = activity.to_numpy()
    times, cells = activity.index, activity.columns
    cut = levels.reindex(cells).to_numpy()
    flag = flags.to_numpy()
    seen_hits = set()
    next_open = np.zeros(len(cells), dtype=int)
    dates = times.normalize()
    occupied = Counter()
    settlements = defaultdict(list)
    daily_counts = defaultdict(Counter)
    issued = ledger.set_index(["bin_start", "cell"], verify_integrity=True)
    if len(issued) != int(flag.sum()):
        raise AssertionError("Flag and ledger counts differ")
    for t, date in enumerate(dates):
        for origin, c in settlements.pop(t, []):
            observation = x[origin + 1 : t + 1, c]
            if np.isfinite(observation).all() and np.any(observation > cut[c]):
                occupied[dates[origin]] -= 1
            assert occupied[dates[origin]] >= 0
        for c in np.flatnonzero(flag[t]):
            if t < next_open[c] or not np.isfinite(x[t, c]) or x[t, c] > cut[c]:
                raise AssertionError(
                    "An issued alarm was in cooldown, missing, or already high"
                )
            next_open[c] = t + HORIZON
            occupied[date] += 1
            if occupied[date] > 12:
                raise AssertionError(
                    "Daily reservations exceeded before a verified refund"
                )
            settlements[t + HORIZON].append((t, c))
            rec = issued.loc[(times[t], cells[c]), :]
            assert (
                rec.score == probabilities.iat[t, c]
                and rec.issued_at == times[t] + TEN_MIN
            )
            daily_counts[date]["alerts_issued"] += 1
            onset = first.get((t, c))
            if onset is None:
                valid = (t, c) in first
                daily_counts[date][
                    "false_alerts" if valid else "unscorable_alerts"
                ] += 1
                assert rec.outcome == ("false" if valid else "censored")
                assert pd.isna(rec.onset_at) and pd.isna(rec.lead_minutes)
            else:
                assert (onset, c) not in seen_hits
                seen_hits.add((onset, c))
                lead = (onset - t - 1) * 10
                assert (
                    rec.outcome == "hit"
                    and rec.onset_at == times[onset]
                    and rec.lead_minutes == lead
                )
                onset_counts = daily_counts[dates[onset]]
                onset_counts["hits"] += 1
                onset_counts["hits_at_least_10min_before_start"] += int(lead >= 10)
                onset_counts["hits_at_least_20min_before_start"] += int(lead >= 20)
    for d, row in daily.iterrows():
        for field in (
            "alerts_issued",
            "false_alerts",
            "unscorable_alerts",
            "hits",
            "hits_at_least_10min_before_start",
            "hits_at_least_20min_before_start",
        ):
            assert row[field] == daily_counts[d][field], (d, field)
        assert row.false_alerts <= 12


def assess(fold, arm, activity, levels, scores, flags):
    """Score one test-only fold. Test dates are local and the ledger starts empty."""
    if not (
        len(activity.columns) == 24
        and activity.columns.is_unique
        and levels.index.is_unique
    ):
        raise ValueError("Expected 24 distinct cell IDs and unique thresholds")
    if set(activity.columns) != set(levels.index) or not np.isfinite(levels).all():
        raise ValueError("Activity and levels must cover the same finite cutoffs")
    if activity.index.tz is None or not activity.index.is_unique:
        raise ValueError("Expected unique timezone-aware bin starts")
    for frame in (scores, flags):
        if not frame.index.equals(activity.index) or not frame.columns.equals(
            activity.columns
        ):
            raise ValueError(
                "Scores and alarms must use the exact activity clock and column order"
            )
    if not all(dtype == bool for dtype in flags.dtypes):
        raise ValueError("Alarm flags must be a boolean DataFrame")
    clock = activity.index.tz_convert(TZ)
    if (
        clock[0] != clock[0].normalize()
        or clock[-1] + TEN_MIN != (clock[-1] + TEN_MIN).normalize()
    ):
        raise ValueError("Expected complete local test dates")
    cells = sorted(levels.index)
    activity, scores, flags = (
        f.loc[:, cells].set_axis(clock) for f in (activity, scores, flags)
    )
    levels = levels.reindex(cells)
    p = scores.to_numpy()
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Every test row needs a finite probability")
    targets = make_targets(activity, levels)
    valid = targets.labels.notna().to_numpy()
    ti, ci = np.where(valid)
    first, events, seen, grid_days = enumerate_outcomes(
        activity.to_numpy(), levels.to_numpy(), clock.date
    )
    assert len(first) == len(ti)
    y = np.fromiter(
        (first[t, c] is not None and first[t, c] >= t + 3 for t, c in zip(ti, ci)),
        bool,
        count=len(ti),
    )
    np.testing.assert_array_equal(y, targets.next_onset[ti, ci] >= ti + 3)
    _, daily = evaluate(flags.astype(float), targets, 0.5)
    ledger = scored_ledger(flags, scores, targets)
    audit_flags(activity, levels, scores, flags, first, daily, ledger)
    event_days = Counter(clock[t].date() for t, c in events)
    exposure = Counter(d for d, c in grid_days)
    for d, row in daily.iterrows():
        assert (
            row.events == event_days[d.date()] and row.grid_days == exposure[d.date()]
        )
        assert row.observed_onsets == seen[d.date()]
    index = pd.MultiIndex.from_arrays(
        [clock[ti], np.asarray(cells)[ci]], names=["time", "cell"]
    )
    origins = pd.DataFrame({"early": y, "score": p[ti, ci]}, index=index)
    daily = daily.assign(
        window_positives=origins.early.groupby(clock[ti].normalize())
        .sum()
        .reindex(daily.index, fill_value=0)
    )
    digest = sha256(np.ascontiguousarray(p, dtype="<f8").tobytes()).hexdigest()
    return ArmRun(fold, arm, origins, daily, ledger, digest)


def paired_summary(scope, grouped, fold_names, n_boot, seed):
    arms = sorted(grouped[fold_names[0]])
    if PRIMARY not in arms:
        raise ValueError("Missing feedback arm")
    for name in fold_names:
        group = grouped[name]
        if set(group) != set(arms):
            raise ValueError("Different arm roster across folds")
        common = group[PRIMARY]
        for arm, run in group.items():
            if not run.origins.early.equals(common.origins.early):
                raise ValueError(f"{name}/{arm} has different valid origins or truth")
            if not run.daily[["grid_days", "events", "evaluable_origins"]].equals(
                common.daily[["grid_days", "events", "evaluable_origins"]]
            ):
                raise ValueError("Unpaired daily denominators")
        for family in [
            ("v2_fixed", "v3_quantile", PRIMARY),
            ("rolling_calendar", "calendar_feedback"),
        ]:
            if len({group[a].score_hash for a in family if a in group}) > 1:
                raise ValueError(f"Frozen score families diverged in {name}: {family}")
    reference = [grouped[f][PRIMARY] for f in fold_names]
    dates = pd.DatetimeIndex(
        np.concatenate([r.daily.index.to_numpy() for r in reference])
    )
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Folds overlap or are out of order")
    common_origins = pd.concat([r.origins for r in reference])
    days = dates.get_indexer(common_origins.index.get_level_values("time").normalize())
    y = common_origins.early.to_numpy()
    weights = block_weights([len(r.daily) for r in reference], n_boot, seed)
    ranked = {}
    draws = {}
    metrics = []
    for arm in arms:
        runs = [grouped[f][arm] for f in fold_names]
        signature = tuple(r.score_hash for r in runs)
        if signature not in ranked:
            p = np.concatenate([r.origins.score.to_numpy() for r in runs])
            ranked[signature] = ranked_metrics(y, p, days, weights)[0]
            if np.any(y):
                np.testing.assert_allclose(
                    ranked[signature][0], average_precision_score(y, p), rtol=1e-12
                )
        d = pd.concat([r.daily for r in runs])
        ledger = pd.concat([r.ledger for r in runs], ignore_index=True)

        def total(col):
            return weights @ d[col].to_numpy(dtype=np.int64)

        early = total("hits_at_least_20min_before_start")
        events = total("events")
        false = total("false_alerts")
        exposure = total("grid_days")
        draws[arm] = {
            "AP": ranked[signature],
            "early_hits": early,
            "early_recall": ratio(early, events),
            "false_alerts_per_grid_day": ratio(false, exposure),
        }
        leads = ledger.loc[ledger.outcome == "hit", "lead_minutes"]
        early_leads = leads[leads >= 20]
        metrics.append(
            dict(
                scope=scope,
                arm=arm,
                **{m: v[0] for m, v in draws[arm].items()},
                events=events[0],
                false_alerts=false[0],
                grid_days=exposure[0],
                hits=int(len(leads)),
                median_lead_minutes=float(leads.median()) if len(leads) else np.nan,
                median_early_lead_minutes=float(early_leads.median())
                if len(early_leads)
                else np.nan,
                alerts=int(len(ledger)),
                censored=int((ledger.outcome == "censored").sum()),
                max_daily_false_alerts=int(d.false_alerts.max()),
                evaluable_origins=len(y),
                window_positives=int(y.sum()),
                window_prevalence=y.mean(),
                days=len(d),
            )
        )
    contrasts = []
    for other in arms:
        if other == PRIMARY:
            continue
        for metric in METRICS:
            delta = draws[PRIMARY][metric] - draws[other][metric]
            finite = delta[1:][np.isfinite(delta[1:])]
            interval = (
                np.quantile(finite, [0.025, 0.975]) if len(finite) else [np.nan, np.nan]
            )
            contrasts.append(
                dict(
                    scope=scope,
                    primary=PRIMARY,
                    comparator=other,
                    metric=metric,
                    delta=delta[0],
                    lo95=interval[0],
                    hi95=interval[1],
                    n_boot=n_boot,
                    valid_replicates=len(finite),
                    seed=seed,
                    block_days=2,
                )
            )
    return metrics, contrasts


def write_results(runs, output, *, n_boot=4000, seed=SEED):
    """Write daily accounting, individual decisions, and fold/pooled paired CIs."""
    runs = list(runs)
    grouped = defaultdict(dict)
    for run in runs:
        if run.arm in grouped[run.fold]:
            raise ValueError("Duplicate fold and arm")
        grouped[run.fold][run.arm] = run
    if not grouped:
        raise ValueError("No evaluated arms")
    dev = sorted(
        (f for f in grouped if f != "holiday"),
        key=lambda f: next(iter(grouped[f].values())).daily.index[0],
    )
    scopes = {f: [f] for f in grouped}
    if len(dev) > 1:
        scopes["pooled_oof"] = dev
    metrics, contrasts = [], []
    for scope, folds in scopes.items():
        m, c = paired_summary(scope, grouped, folds, n_boot, seed)
        metrics.extend(m)
        contrasts.extend(c)
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    daily = pd.concat(
        [r.daily.reset_index().assign(fold=r.fold, arm=r.arm) for r in runs],
        ignore_index=True,
    )
    alerts = pd.concat(
        [r.ledger.assign(fold=r.fold, arm=r.arm) for r in runs], ignore_index=True
    )
    metrics = pd.DataFrame(metrics)
    contrasts = pd.DataFrame(contrasts)
    for frame, name in [
        (metrics, "metrics.csv"),
        (contrasts, "contrasts.csv"),
        (daily, "daily.csv"),
        (alerts, "alerts.csv.gz"),
    ]:
        frame.to_csv(dest / name, index=False, float_format="%.17g")
    return metrics, contrasts
