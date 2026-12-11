"""Recompute the prespecified tree contrast from development panels and saved predictions."""

from pathlib import Path
from collections import Counter, defaultdict
import hashlib, json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "stage2/results"
modelnames = ["tree_near_early", "tree_far_early", "tree_control_early"]
levels = pd.read_csv(
    root / "results/event_thresholds.csv", index_col=0, float_precision="round_trip"
).train_p95
pieces = []
hashes = {}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


for folder in ["data", "data/extension"]:
    f = root / folder / "activity.csv.gz"
    hashes[str(f.relative_to(root))] = digest(f)
    assert (
        digest(f)
        == json.loads((f.parent / "manifest.json").read_text())["panel_sha256"]
    )
    d = pd.read_csv(f, index_col=0)
    d.index = pd.to_datetime(d.index, utc=True).tz_convert("Europe/Rome")
    d.columns = d.columns.astype(int)
    pieces.append(d[levels.index])
obs = pd.concat(pieces)
assert obs.index[-1] == pd.Timestamp("2013-12-23 23:50", tz="Europe/Rome")
cuts = ["2013-11-25", "2013-12-03", "2013-12-10", "2013-12-17", "2013-12-24"]
cuts = [pd.Timestamp(x, tz="Europe/Rome") for x in cuts]


def outcomes(x):
    low = (x <= levels.to_numpy()) & np.isfinite(x)
    w = np.lib.stride_tricks.sliding_window_view(x, 7, axis=0)
    valid = np.isfinite(w).all(axis=2) & low[:-6]
    above = w[:, :, 1:] > levels.to_numpy()[None, :, None]
    lag = np.full(x.shape, -2, int)
    lag[:-6] = np.where(
        valid, np.where(above.any(axis=2), above.argmax(axis=2) + 1, -1), -2
    )
    return low, lag


def threshold(p, low, lag, day):
    m = lag != -2
    exposures = sum(m[day == d].any(axis=0).sum() for d in np.unique(day))
    best = (0, 0, float("inf"))
    levels_cand = np.unique(
        np.percentile(p[m], np.arange(101))
    )  # inclusive integer percentiles
    for limit in levels_cand:
        ts, cs = np.where(low & (p >= limit))
        next_available = [0] * p.shape[1]
        early, false = 0, 0
        for t, c in zip(ts, cs):
            if t >= next_available[c]:
                next_available[c] = t + 6
                early += lag[t, c] >= 3
                false += lag[t, c] == -1
        if 2 * false <= exposures:
            best = max(best, (int(early), -int(false), float(limit)))
    return best[2]


def deploy(p, low, lag, day, level):
    free_at = np.zeros(p.shape[1], int)
    bills = Counter()
    settlement = defaultdict(list)
    early = false = 0
    matches = set()
    for t, d in enumerate(day):
        for t0, c in settlement[t]:
            if lag[t0, c] > 0:
                bills[day[t0]] -= 1
        candidates = np.where(low[t] & (p[t] >= level) & (free_at <= t))[0]
        for c in sorted(candidates, key=lambda c: (-p[t, c], levels.index[c]))[
            : 12 - bills[d]
        ]:
            free_at[c] = t + 6
            settlement[t + 6].append((t, c))
            bills[d] += 1
            f = lag[t, c]
            early += f >= 3
            false += f == -1
            if f > 0:
                assert (t + f, c) not in matches
                matches.add((t + f, c))
    return int(early), int(false)


items = []
perday = {}
for i in range(3):
    name = f"fold{i + 1}"
    scorepath = out / name / "tree_dev.npz"
    hashes[str(scorepath.relative_to(root))] = digest(scorepath)
    with np.load(scorepath) as z:
        times = pd.to_datetime(z["utc_seconds"], unit="s", utc=True).tz_convert(
            "Europe/Rome"
        )
        assert times.equals(
            pd.date_range(cuts[i], cuts[i + 2], inclusive="left", freq="10min")
        )
        align = pd.Index(z["cells"]).get_indexer(levels.index)
        assert (align >= 0).all()
        cal = times < cuts[i + 1]
        x = obs.loc[times].to_numpy()
        low_c, lag_c = outcomes(x[cal])
        low_t, lag_t = outcomes(x[~cal])
        days_c = times[cal].date
        days_t = times[~cal].date
        valid = lag_t != -2
        t, c = np.where(lag_t > 0)
        nevents = len(set(zip(t + lag_t[t, c], c)))
        grid_days = sum(valid[days_t == d].any(axis=0).sum() for d in np.unique(days_t))
        for model in modelnames:
            p = z[model][:, align]
            cutoff = threshold(p[cal], low_c, lag_c, days_c)
            early, false = deploy(p[~cal], low_t, lag_t, days_t, cutoff)
            lp = np.clip(p[~cal], 1e-6, 1 - 1e-6)
            loss = -np.log2(np.where(lag_t >= 3, lp, 1 - lp))
            byday = np.array(
                [
                    [
                        np.sum(loss[days_t == d][valid[days_t == d]]),
                        valid[days_t == d].sum(),
                    ]
                    for d in sorted(set(days_t))
                ]
            )
            perday[name, model] = byday
            items.append(
                dict(
                    scope=name,
                    model=model,
                    logloss_bits=float(byday[:, 0].sum() / byday[:, 1].sum()),
                    early_hits=early,
                    false_alerts=false,
                    events=nevents,
                    grid_days=int(grid_days),
                    threshold=cutoff,
                    valid_windows=int(valid.sum()),
                )
            )
            print(name, model, "done", flush=True)
for m in modelnames:
    s = [it for it in items if it["model"] == m]
    losses = sum(it["logloss_bits"] * it["valid_windows"] for it in s)
    n = sum(it["valid_windows"] for it in s)
    items.append(
        dict(
            scope="pooled_oof",
            model=m,
            logloss_bits=losses / n,
            valid_windows=n,
            **{
                k: sum(it[k] for it in s)
                for k in ["early_hits", "false_alerts", "events", "grid_days"]
            },
        )
    )
contrasts = []
for scope in ["fold1", "fold2", "fold3", "pooled_oof"]:
    folds = [scope] if scope != "pooled_oof" else ["fold1", "fold2", "fold3"]
    rng = np.random.default_rng(20261210)
    draw = []
    for _ in folds:
        s = rng.integers(0, 7, size=(4000, 4))
        d = np.column_stack(
            [
                s[:, 0],
                (s[:, 0] + 1) % 7,
                s[:, 1],
                (s[:, 1] + 1) % 7,
                s[:, 2],
                (s[:, 2] + 1) % 7,
                s[:, 3],
            ]
        )
        draw.append(d)
    for a, b in [
        (modelnames[0], modelnames[1]),
        (modelnames[0], modelnames[2]),
        (modelnames[1], modelnames[2]),
    ]:
        point_sum = n = 0
        boot_sum = np.zeros(4000)
        boot_n = np.zeros(4000)
        for fold, sampled in zip(folds, draw):
            a_loss, units = perday[fold, a].T
            b_loss, units_b = perday[fold, b].T
            np.testing.assert_array_equal(units, units_b)
            gain = b_loss - a_loss
            point_sum += gain.sum()
            n += units.sum()
            boot_sum += gain[sampled].sum(axis=1)
            boot_n += units[sampled].sum(axis=1)
        intervals = np.quantile(boot_sum / boot_n, [0.025, 0.975])
        contrasts.append(
            dict(
                scope=scope,
                arm_A=a,
                arm_B=b,
                loss_B_minus_A_bits=float(point_sum / n),
                lo95=float(intervals[0]),
                hi95=float(intervals[1]),
            )
        )
data = dict(
    development_only=True,
    dates="2013-12-03 through 2013-12-23",
    seed=20261210,
    n_boot=4000,
    block_days=2,
    independence="Reads the saved three calibrated-period/test probability bundles, observed activity panels and archived within-cell P95s. Training and its scores are shared. The independent checker implements future-window labels, percentile threshold selection, quota/cooldown replay, base-2 loss and paired stratified date draws without importing study evaluation or alarm code.",
    sha256=hashes,
    metrics=items,
    paired_contrasts=contrasts,
    sign="loss(B) minus loss(A), in bits per valid origin.",
    cross_check="Independent values produced before comparison with main output",
)
(out / "primary_independent_replay.json").write_text(
    json.dumps(data, indent=2, allow_nan=False) + "\n"
)
for x in contrasts:
    if x["scope"] == "pooled_oof" or x["arm_B"] == modelnames[1]:
        print(x)
