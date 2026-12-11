"""Locked baselines for first-onset warning with pooled grid-cell models."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from features import clock


PARAMS = dict(
    objective="binary",
    n_estimators=140,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=100,
    reg_lambda=2.0,
    subsample=1.0,
    colsample_bytree=1.0,
    max_bin=127,
    random_state=20261210,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
    n_jobs=3,
)


def seasonal_keys(index):
    dt = clock(pd.DatetimeIndex(index.get_level_values("time")))
    return pd.DataFrame(
        {
            "cell": index.get_level_values("cell"),
            "weekday": dt.dayofweek,
            "slot30": (dt.hour * 60 + dt.minute) // 30,
        }
    )


def seasonal_score(y_train, predict_index):
    """Half-hour slot and weekday frequencies, shrunk to cell/slot and cell rates."""
    prior_weight = 12.0
    train = seasonal_keys(y_train.index).assign(target=y_train.to_numpy())
    output = seasonal_keys(predict_index)
    rate = np.full(len(output), train.target.mean())
    for keys in [["cell"], ["cell", "slot30"], ["cell", "weekday", "slot30"]]:
        stats = train.groupby(keys, as_index=False).target.agg(["sum", "count"])
        stats = output.merge(stats, on=keys, how="left", sort=False)[
            ["sum", "count"]
        ].fillna(0)
        rate = (stats["sum"].to_numpy() + prior_weight * rate) / (
            stats["count"].to_numpy() + prior_weight
        )
    return rate


def fit_scores(X, y_train, predict_index):
    """Train three fixed LightGBM models. Predict only strictly later rows.

    y_train must already have purged all lookahead crossing the training end.
    The returned scores preserve the requested index order.
    """
    y_train = y_train.dropna().astype(float)
    if y_train.index.names != ["time", "cell"] or predict_index.names != [
        "time",
        "cell",
    ]:
        raise ValueError("Expected MultiIndex names time and cell")
    if (
        not X.index.is_unique
        or not y_train.index.is_unique
        or not predict_index.is_unique
    ):
        raise ValueError("Duplicate observations")
    if len(predict_index) == 0 or set(y_train.unique()) != {0, 1}:
        raise ValueError("Need nonempty later origins and both training classes")
    if (
        y_train.index.get_level_values("time").max()
        >= predict_index.get_level_values("time").min()
    ):
        raise ValueError("Training and prediction periods overlap")
    training = X.loc[y_train.index]
    future = X.loc[predict_index]
    common = [c for c in X if not c.startswith(("neighbor_", "distant_"))]
    scores = pd.DataFrame(
        {"seasonal": seasonal_score(y_train, predict_index)}, index=predict_index
    )
    models = {}
    for arm in ["local", "neighbor", "distant"]:
        columns = (
            common
            if arm == "local"
            else common + [c for c in X if c.startswith(arm + "_")]
        )
        clf = LGBMClassifier(**PARAMS).fit(training[columns], y_train)
        scores[arm] = clf.predict_proba(future[columns])[:, 1]
        models[arm] = clf
    return scores, models
