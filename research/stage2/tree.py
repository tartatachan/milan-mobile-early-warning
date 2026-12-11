"""Fixed-capacity binary and first-onset hazard boosters."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluation import make_targets
from models import PARAMS, seasonal_score
from stage2.study import FIT_START, FOLDS, timestamp, OUT


def columns(name, feature_names):
    arm = name.split("_")[1]
    prefixes = ["local_"]
    if arm != "local":
        prefixes.append("residual_")
    if arm not in ["local", "residual"]:
        prefixes.append("macro_")
    if arm in ["near", "far"]:
        prefixes.append(arm + "_")
        if name.endswith("_now"):
            prefixes.append("now_" + arm + "_")
    return [c for c in feature_names if c.startswith(tuple(prefixes))]


def grid_clock(d):
    return pd.to_datetime(d["utc_seconds"], unit="s", utc=True).tz_convert(
        "Europe/Rome"
    )


def fit_all(path, fold):
    folder = OUT / fold / "models"
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(path) as d:
        clock, cell = grid_clock(d), d["cells"]
        use = clock >= timestamp(FIT_START)
        assert clock[-1] + pd.Timedelta(minutes=10) == timestamp(FOLDS[fold][0])
        activity = pd.DataFrame(d["activity"][use], index=clock[use], columns=cell)
        outcome = make_targets(activity, pd.Series(d["cutoffs"], index=cell))
        t, k = np.where(outcome.labels.notna().to_numpy())
        first = outcome.next_onset[t, k]
        lag = np.where(first >= 0, first - t, 0)
        y = lag >= 3
        names = d["feature_names"].tolist()
        data = pd.DataFrame(d["X"][use][t, k], columns=names)
        keys = pd.MultiIndex.from_arrays(
            [clock[use][t], cell[k]], names=["time", "cell"]
        )
    pd.Series(y.astype(int), index=keys, name="y").to_csv(folder / "calendar.csv.gz")
    from stage2.study import TREE

    for name in TREE:
        if name == "calendar":
            continue
        selected = columns(name, names)
        features, label = data[selected], y
        if name.endswith("_hazard"):
            # A row exits the risk set immediately after its first upcrossing;
            # six event-free bins are right-censored at the prediction horizon.
            duration = np.where(lag > 0, lag, 6)
            row, time_bin = np.where(np.arange(1, 7)[None, :] <= duration[:, None])
            features = (
                features.iloc[row]
                .reset_index(drop=True)
                .assign(hazard_step=time_bin + 1)
            )
            label = lag[row] == time_bin + 1
        booster = lgb.LGBMClassifier(**{**PARAMS, "n_jobs": 2})
        booster.fit(features, label)
        booster.booster_.save_model(str(folder / (name + ".txt")))


def predict_all(path, fold, start, end, output):
    from stage2.study import TREE

    folder = OUT / fold / "models"
    with np.load(path) as d:
        clock, cells = grid_clock(d), d["cells"]
        use = (clock >= timestamp(start)) & (clock < timestamp(end))
        clock = clock[use]
        assert clock[0] == timestamp(start) and clock[-1] + pd.Timedelta(
            minutes=10
        ) == timestamp(end)
        names = d["feature_names"].tolist()
        frame = pd.DataFrame(d["X"][use].reshape(-1, len(names)), columns=names)
    idx = pd.MultiIndex.from_product([clock, cells], names=["time", "cell"])
    train = pd.read_csv(folder / "calendar.csv.gz")
    train.time = pd.to_datetime(train.time, utc=True).dt.tz_convert("Europe/Rome")
    out = dict(utc_seconds=clock.as_unit("s").asi8, cells=cells)
    for name in TREE:
        if name == "calendar":
            p = seasonal_score(train.set_index(["time", "cell"]).y, idx)
        else:
            model = lgb.Booster(model_file=str(folder / (name + ".txt")))
            x = frame[columns(name, names)]
            if name.endswith("_hazard"):
                hazards = np.column_stack(
                    [
                        model.predict(x.assign(hazard_step=h), num_threads=2)
                        for h in range(1, 7)
                    ]
                )
                survival = np.cumprod(1 - hazards, axis=1)
                p = survival[:, 1] - survival[:, 5]
            else:
                p = model.predict(x, num_threads=2)
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        out[name] = p.reshape(len(clock), len(cells))
    np.savez_compressed(output, **out)
