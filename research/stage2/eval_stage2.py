"""Frozen fold evaluation for cellular early warnings.

CLI config paths are relative to the config file. Score CSVs have time, cell and
one or more named probability columns. Test intervals are half-open local dates.
Top-decile retrieval is an offline pooled ranking. Ties use earliest origin,
then smaller integer cell ID. Average precision groups equal scores together.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import audit_followup
from alarm_policy import fit_threshold
from budget_guard import issue_alerts, scored_ledger
from evaluation import evaluate, make_targets

TZ = "Europe/Rome"
SEED = 20261210
LOSS_CLIP = 1e-6
H = 6
METRICS = (
    "logloss_bits",
    "AP",
    "top_decile_recall",
    "cross_sectional_top3_recall",
    "early_event_recall",
    "false_alerts_per_grid_day",
)


@dataclass
class FoldResult:
    name: str
    group: str
    origins: pd.DataFrame
    scores: pd.DataFrame
    daily: pd.DataFrame
    ledger: pd.DataFrame
    thresholds: pd.DataFrame


def local_midnight(value):
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize(TZ) if stamp.tz is None else stamp.tz_convert(TZ)
    if stamp != stamp.normalize():
        raise ValueError("Fold boundaries must be local midnight")
    return stamp


def digest(frame):
    h = hashlib.sha256()
    h.update(np.asarray(frame.index.asi8, dtype="<i8").tobytes())
    h.update(np.asarray(frame.columns, dtype="<i8").tobytes())
    h.update(np.asarray(frame.to_numpy(), dtype="<f8", order="C").tobytes())
    return h.hexdigest()


def early_loss(y, score):
    p = np.clip(score, LOSS_CLIP, 1 - LOSS_CLIP)
    return np.where(y, -np.log2(p), -np.log2(1 - p))


def evaluate_fold(
    fold,
    activity,
    cutoffs,
    scores,
    cal_start,
    test_start,
    test_end,
    *,
    group="preholiday",
):
    """Fit one threshold per model on calibration only; freeze for all test bins."""
    start, release, end = map(local_midnight, (cal_start, test_start, test_end))
    if not start < release < end:
        raise ValueError("Invalid calibration/test window")
    if (
        not activity.index.is_unique
        or activity.index.tz is None
        or not activity.columns.is_unique
    ):
        raise ValueError("Expected unique timestamp and cell coordinates")
    cells = pd.Index(sorted(map(int, cutoffs.index)))
    if (
        len(cells) != 24
        or not cutoffs.index.is_unique
        or not np.isfinite(cutoffs).all()
    ):
        raise ValueError("Expected the 24 frozen cell IDs with finite levels")
    clock = pd.date_range(start, end, freq="10min", inclusive="left")
    activity = activity.loc[clock, cells]
    levels = cutoffs.reindex(cells)
    cal, test = (
        activity.loc[activity.index < release],
        activity.loc[activity.index >= release],
    )
    cal_y, test_y = make_targets(cal, levels), make_targets(test, levels)
    valid = test_y.labels.notna().to_numpy()
    t, c = np.where(valid)
    onset = test_y.next_onset[t, c]
    early = onset >= t + 3
    assert ((onset < 0) | ((onset > t) & (onset <= t + H))).all()
    origin_index = pd.MultiIndex.from_arrays(
        [test.index[t], cells[c]], names=["time", "cell"]
    )
    origins = pd.DataFrame(
        {
            "early": early,
            "first_onset_lead_minutes": np.where(onset >= 0, (onset - t - 1) * 10, -1),
        },
        index=origin_index,
    )
    # Independent enumeration does not consume model scores.
    first, events, _, _ = audit_followup.enumerate_outcomes(
        test.to_numpy(), levels.to_numpy(), test.index.date
    )
    assert len(first) == len(origins)
    for i, (r, k) in enumerate(zip(t, c)):
        assert first[r, k] == (onset[i] if onset[i] >= 0 else None)
    if isinstance(scores, pd.DataFrame):
        if scores.index.names != ["time", "cell"] or not scores.index.is_unique:
            raise ValueError("Scores require unique (time,cell) index")
        scores = {m: scores[m].unstack("cell") for m in scores}
    if not scores:
        raise ValueError("No model scores")
    ledgers, days, thresholds = [], [], []
    stored = {}
    for model, frame in scores.items():
        frame = frame.loc[clock, cells]
        if not frame.index.equals(clock) or not frame.columns.equals(cells):
            raise ValueError("Score axes differ from common clock")
        p = frame.to_numpy()
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError(f"{model}: invalid probability")
        calibration = frame.loc[cal.index]
        locked = fit_threshold(calibration, cal_y, budget=0.5)
        # Calendar and thresholds are fixed before constructing the test ledger.
        test_days = test.index.normalize().unique()
        daily_level = pd.Series(locked, index=test_days)
        pred = frame.loc[test.index]
        flags = issue_alerts(test, pred, levels, daily_level, daily_slots=12)
        calls, _ = audit_followup.replay(
            test,
            levels.to_numpy(),
            pred.to_numpy(),
            {d.date(): locked for d in test_days},
            guarded=True,
        )
        assert set(calls) == set(zip(*np.where(flags.to_numpy())))
        metrics, daily = evaluate(flags.astype(float), test_y, 0.5)
        ledger = scored_ledger(flags, pred, test_y)
        confirmed = ledger[ledger.outcome == "hit"]
        assert not confirmed.duplicated(["onset_at", "cell"]).any()
        assert len(events) == metrics["events"]
        assert len(ledger) == metrics["alerts_issued"]
        assert (ledger.outcome == "false").sum() == metrics["false_alerts"]
        assert (ledger.lead_minutes >= 20).sum() == metrics[
            "hits_at_least_20min_before_start"
        ]
        assert daily.false_alerts.max() <= 12
        for row in ledger.itertuples(index=False):
            r, k = test.index.get_loc(row.bin_start), cells.get_loc(row.cell)
            future = first.get((r, k))
            kind = (
                "censored"
                if (r, k) not in first
                else ("false" if future is None else "hit")
            )
            assert kind == row.outcome and row.score == calls[r, k]
            assert row.issued_at == row.bin_start + pd.Timedelta(minutes=10)
            if kind == "hit":
                assert (
                    row.onset_at == test.index[future]
                    and row.lead_minutes == (future - r - 1) * 10
                )
        yscore = pred.to_numpy()[t, c]
        stored[model] = yscore
        # t,c are in time then ascending numeric cell-ID order. Stable within-clock
        # sorting therefore gives the same cell tie break as pooled top-decile.
        grid = np.full(pred.shape, -np.inf)
        grid[t, c] = yscore
        select = np.argsort(-grid, axis=1, kind="stable")[:, :3]
        selected = np.zeros(pred.shape, dtype=bool)
        np.put_along_axis(selected, select, True, axis=1)
        dates, ids = np.unique(test.index.normalize(), return_inverse=True)
        assert daily.index.equals(pd.DatetimeIndex(dates)) and metrics[
            "evaluable_origins"
        ] == len(t)
        daily = daily.assign(
            window_positive=np.bincount(
                ids[t], weights=early, minlength=len(dates)
            ).astype(int),
            top3_positive=np.bincount(
                ids[t], weights=(early & selected[t, c]), minlength=len(dates)
            ).astype(int),
            sum_logloss_bits=np.bincount(
                ids[t], weights=early_loss(early, yscore), minlength=len(dates)
            ),
        )
        days.append(daily.reset_index().assign(fold=fold, model=model))
        ledgers.append(ledger.assign(fold=fold, model=model))
        thresholds.append(
            dict(
                fold=fold,
                model=model,
                cal_start=start,
                cal_end_exclusive=release,
                test_start=release,
                test_end_exclusive=end,
                threshold=locked,
                cal_budget=0.5,
                daily_slots=12,
                cal_evaluable_origins=int(cal_y.labels.notna().sum().sum()),
                cal_probability_sha256=digest(calibration),
                test_probability_sha256=digest(pred),
            )
        )
    return FoldResult(
        fold,
        group,
        origins,
        pd.DataFrame(stored, index=origin_index),
        pd.concat(days, ignore_index=True),
        pd.concat(ledgers, ignore_index=True),
        pd.DataFrame(thresholds),
    )


def block_weights(fold_lengths, n_boot, seed):
    """Sample consecutive 2-day circular blocks within each original fold."""
    rng = np.random.default_rng(seed)
    parts = []
    for n in fold_lengths:
        if n < 2 and n_boot:
            raise ValueError("At least two days needed per block-bootstrap stratum")
        starts = rng.integers(n, size=(n_boot, (n + 1) // 2))
        days = (
            ((starts[:, :, None] + np.arange(2)) % n).reshape(n_boot, -1)[:, :n]
            if n_boot
            else np.empty((0, n), int)
        )
        counts = np.zeros((n_boot, n), dtype=np.int32)
        np.add.at(counts, (np.arange(n_boot)[:, None], days), 1)
        parts.append(counts)
    w = np.concatenate(parts, axis=1)
    return np.vstack([np.ones(w.shape[1], dtype=np.int32), w])


def ratio(a, b):
    return np.divide(
        a,
        b,
        out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
        where=b != 0,
    )


def ranked_metrics(y, p, day, w):
    """Exact pooled AP and top-decile recall for each date multiplicity vector.

    AP needs the cumulative counts at each distinct score containing positives.
    Date-specific prefix counts avoid re-sorting or expanding repeated dates.
    Top-decile uses binary search on the cumulative multiplicities. Repeated
    copies of a tied origin have identical labels, including at the cutoff.
    """
    n, d = len(y), w.shape[1]
    if not n:
        raise ValueError("No evaluable test origins")
    ranked = np.argsort(-p, kind="stable")
    probability, label, date = p[ranked], y[ranked], day[ranked]
    one_day = date[:, None] == np.arange(d)[None, :]
    count = np.zeros((n + 1, d), dtype=np.int32)
    yes = np.zeros_like(count)
    np.cumsum(one_day, axis=0, out=count[1:])
    np.cumsum(one_day & label[:, None], axis=0, out=yes[1:])
    total, positives = w @ count[-1], w @ yes[-1]
    result_ap = np.full(len(w), np.nan)
    if label.any():
        end = np.searchsorted(
            -probability, np.unique(-probability[label]), side="right"
        )
        all_ge = count[end].T.astype(float)
        yes_ge = yes[end].T.astype(float)
        yes_eq = np.diff(yes_ge, axis=1, prepend=0.0)
        for start in range(0, len(w), 128):
            sl = slice(start, start + 128)
            weights = w[sl].astype(float)
            num = np.einsum("ij,jk->ik", weights, yes_ge)
            den = np.einsum("ij,jk->ik", weights, all_ge)
            prec = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
            positive_ties = np.einsum("ij,jk->ik", weights, yes_eq)
            result_ap[sl] = ratio(np.sum(prec * positive_ties, axis=1), positives[sl])
    k = (total + 9) // 10
    lo, hi = np.zeros(len(w), int), np.full(len(w), n, int)
    while (lo < hi).any():
        mid = (lo + hi) // 2
        smaller = np.einsum("ij,ij->i", w, count[mid]) < k
        lo = np.where(smaller, mid + 1, lo)
        hi = np.where(smaller, hi, mid)
    old = np.maximum(lo - 1, 0)
    pos_before = np.einsum("ij,ij->i", w, yes[old])
    size_before = np.einsum("ij,ij->i", w, count[old])
    pos_at_k = pos_before + (k - size_before) * label[old]
    return result_ap, ratio(pos_at_k, positives), int(pos_at_k[0]), int(k[0])


def summarize(scope, folds, contrasts, n_boot, seed):
    y = np.concatenate([f.origins.early.to_numpy() for f in folds])
    dfs = [f.daily for f in folds]
    calendars = [pd.DatetimeIndex(sorted(set(d.date))) for d in dfs]
    clock = pd.DatetimeIndex(np.concatenate([d.to_numpy() for d in calendars]))
    if not clock.is_monotonic_increasing or not clock.is_unique:
        raise ValueError("Evaluation folds overlap or are out of order")
    day = np.concatenate(
        [
            clock.get_indexer(f.origins.index.get_level_values("time").normalize())
            for f in folds
        ]
    )
    weights = block_weights([len(d) for d in calendars], n_boot, seed)
    scores = pd.concat([f.scores for f in folds])
    if scores.isna().any().any():
        raise ValueError("Model score missing in a pooled fold")
    metric_rows, interval_rows, distributions = [], [], {}
    wanted = {m for pair in contrasts for m in pair}
    missing = wanted - set(scores.columns)
    if missing:
        raise ValueError(f"Contrast has missing model(s): {missing}")
    for model, series in scores.items():
        # Resample only models used by pre-specified contrasts. All have exact
        # point estimates, including models with no requested interval.
        w = weights if model in wanted else weights[:1]
        d = (
            pd.concat([f.daily.loc[f.daily.model == model] for f in folds])
            .set_index("date")
            .loc[clock]
        )
        if len(d) != len(clock):
            raise AssertionError("Duplicate or missing date/model")
        p = series.to_numpy()
        ap, topk, top_count, k = ranked_metrics(y, p, day, w)
        if y.any():
            np.testing.assert_allclose(ap[0], average_precision_score(y, p), rtol=1e-12)

        def summed(field):
            return np.einsum("ij,j->i", w, d[field].to_numpy())

        values = {
            "logloss_bits": ratio(
                summed("sum_logloss_bits"), summed("evaluable_origins")
            ),
            "AP": ap,
            "top_decile_recall": topk,
            "cross_sectional_top3_recall": ratio(
                summed("top3_positive"), summed("window_positive")
            ),
            "early_event_recall": ratio(
                summed("hits_at_least_20min_before_start"), summed("events")
            ),
            "false_alerts_per_grid_day": ratio(
                summed("false_alerts"), summed("grid_days")
            ),
        }
        totals = d.drop(columns=["fold", "model"]).sum()
        metric_rows.append(
            dict(
                scope=scope,
                model=model,
                **{m: v[0] for m, v in values.items()},
                early_windows=int(totals.window_positive),
                evaluable_origins=int(totals.evaluable_origins),
                window_prevalence=float(y.mean()),
                top_decile_k=k,
                top_decile_positives=top_count,
                top3_positives=int(totals.top3_positive),
                events=int(totals.events),
                early_event_hits=int(totals.hits_at_least_20min_before_start),
                hits=int(totals.hits),
                false_alerts=int(totals.false_alerts),
                grid_days=int(totals.grid_days),
                alerts_issued=int(totals.alerts_issued),
                censored=int(totals.unscorable_alerts),
                max_daily_false_alerts=int(d.false_alerts.max()),
                n_days=len(d),
            )
        )
        if model in wanted:
            distributions[model] = values
    for a, b in contrasts:
        for metric in (*METRICS, "net_information_bits"):
            if metric == "net_information_bits":
                difference = (
                    distributions[b]["logloss_bits"] - distributions[a]["logloss_bits"]
                )
                direction = "loss_B_minus_loss_A"
            else:
                difference = distributions[a][metric] - distributions[b][metric]
                direction = "A_minus_B"
            nonmissing = difference[1:][np.isfinite(difference[1:])]
            ci = (
                np.quantile(nonmissing, [0.025, 0.975])
                if len(nonmissing)
                else [np.nan, np.nan]
            )
            interval_rows.append(
                dict(
                    scope=scope,
                    model_a=a,
                    model_b=b,
                    metric=metric,
                    direction=direction,
                    delta=difference[0],
                    lo95=ci[0],
                    hi95=ci[1],
                    n_boot=n_boot,
                    valid_replicates=len(nonmissing),
                    seed=seed,
                    block_days=2,
                    n_days=len(clock),
                )
            )
    return metric_rows, interval_rows


def write_evaluation(folds, output, contrasts=(), n_boot=4000, seed=SEED):
    """Write fold and pooled-OOF results; never pool different study groups."""
    folds = list(folds)
    pairs = list(dict.fromkeys(tuple(p) for p in contrasts))
    if not folds or len({f.name for f in folds}) != len(folds):
        raise ValueError("Missing folds or duplicate fold name")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        key: pd.concat([getattr(f, key) for f in folds], ignore_index=True)
        for key in ["ledger", "daily", "thresholds"]
    }
    for key, path in [
        ("ledger", "alerts.csv.gz"),
        ("daily", "daily.csv"),
        ("thresholds", "thresholds.csv"),
    ]:
        tables[key].to_csv(out / path, index=False, float_format="%.17g")
    predictions = pd.concat(
        [f.origins.join(f.scores).assign(fold=f.name) for f in folds]
    )
    predictions.to_csv(out / "evaluable_predictions.csv.gz", float_format="%.17g")
    all_metrics, intervals = [], []
    scopes = {f.name: [f] for f in folds}
    for group in dict.fromkeys(f.group for f in folds):
        members = [f for f in folds if f.group == group]
        if len(members) > 1:
            key = "pooled_oof" if group == "preholiday" else f"pooled_{group}"
            if key in scopes:
                raise ValueError("Scope name collision")
            scopes[key] = members
    with threadpool_limits(limits=1):
        for name, members in scopes.items():
            rows, ci = summarize(name, members, pairs, n_boot, seed)
            all_metrics.extend(rows)
            intervals.extend(ci)
    metrics = pd.DataFrame(all_metrics)
    paired = pd.DataFrame(intervals)
    metrics.to_csv(out / "metrics.csv", index=False, float_format="%.17g")
    paired.to_csv(out / "contrasts.csv", index=False, float_format="%.17g")
    return metrics, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    root = args.config.resolve().parent
    panels = []
    for name in cfg["panel_paths"]:
        df = pd.read_csv(root / name, index_col=0)
        df.index = audit_followup.dates(df.index)
        df.columns = df.columns.astype(int)
        panels.append(df)
    activity = pd.concat(panels)
    cut = pd.read_csv(
        root / cfg["cutoff_path"], index_col=0, float_precision="round_trip"
    )
    levels = cut["train_p95"]
    folds = []
    for spec in cfg["folds"]:
        scores = []
        for path in spec["score_paths"]:
            batch = pd.read_csv(root / path, float_precision="round_trip")
            batch["time"] = audit_followup.dates(batch.time)
            scores.append(batch.set_index(["time", "cell"], verify_integrity=True))
        scoring = pd.concat(scores, axis=1, verify_integrity=True)
        folds.append(
            evaluate_fold(
                spec["name"],
                activity,
                levels,
                scoring,
                spec["cal_start"],
                spec["test_start"],
                spec["test_end"],
                group=spec.get("group", "preholiday"),
            )
        )
    write_evaluation(
        folds,
        args.output,
        contrasts=cfg.get("contrasts", []),
        n_boot=cfg.get("n_boot", 4000),
        seed=cfg.get("seed", SEED),
    )


if __name__ == "__main__":
    main()
