"""Small oracle comparisons for the paired scoring and frozen-fold clock."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from stage2.eval_stage2 import (
    block_weights,
    evaluate_fold,
    ranked_metrics,
    write_evaluation,
)


def test_actual_ranked_metrics_with_ties_and_duplicate_blocks():
    rng = np.random.default_rng(39)
    groups = np.repeat(np.arange(5), [13, 9, 14, 10, 15])
    y = rng.random(len(groups)) < 0.22
    p = rng.choice([0.1, 0.3, 0.7, 0.9], size=len(groups))
    w = block_weights([3, 2], 32, 112)
    np.testing.assert_array_equal(w[:, :3].sum(axis=1), 3)
    np.testing.assert_array_equal(w[:, 3:].sum(axis=1), 2)
    ap, recalls, _, _ = ranked_metrics(y, p, groups, w)
    for i, weights in enumerate(w):
        ix = np.repeat(np.arange(len(y)), weights[groups])
        order = np.argsort(-p[ix], kind="stable")
        cutoff = (len(ix) + 9) // 10
        if y[ix].any():
            assert ap[i] == pytest.approx(average_precision_score(y[ix], p[ix]))
            assert recalls[i] == pytest.approx(
                y[ix[order[:cutoff]]].sum() / y[ix].sum()
            )
        else:
            assert np.isnan(ap[i]) and np.isnan(recalls[i])


def test_fold_calibration_is_locked_and_exports_match(tmp_path):
    index = pd.date_range(
        "2013-11-01", "2013-11-06", inclusive="left", freq="10min", tz="Europe/Rome"
    )
    cells = pd.Index(np.arange(24))
    rng = np.random.default_rng(51)
    data = pd.DataFrame(rng.random((len(index), 24)), index=index, columns=cells)
    score = pd.DataFrame(
        rng.choice([0.1, 0.4, 0.8], size=data.shape), index=index, columns=cells
    )
    cut = pd.Series(0.96, index=cells)
    opts = ("2013-11-01", "2013-11-03", "2013-11-06")
    r = evaluate_fold("test", data, cut, {"A": score, "B": 1 - score}, *opts)
    changed = score.copy()
    changed.loc["2013-11-03":, :] = 0.05
    new = evaluate_fold("test", data, cut, {"A": changed}, *opts)
    old = r.thresholds.iloc[0]
    again = new.thresholds.iloc[0]
    assert old.threshold == again.threshold
    assert old.cal_probability_sha256 == again.cal_probability_sha256
    assert old.test_probability_sha256 != again.test_probability_sha256
    met, ci = write_evaluation([r], tmp_path, [("A", "B")], n_boot=16, seed=51)
    assert met.early_windows.min() > 0 and (met.max_daily_false_alerts <= 12).all()
    df = ci.set_index("metric")
    assert df.loc["net_information_bits", "delta"] == -df.loc["logloss_bits", "delta"]
    assert df.loc["net_information_bits", "lo95"] == pytest.approx(
        -df.loc["logloss_bits", "hi95"]
    )
    assert (
        len(pd.read_csv(tmp_path / "evaluable_predictions.csv.gz"))
        == met.evaluable_origins[0]
    )
    assert len(pd.read_csv(tmp_path / "alerts.csv.gz")) == met.alerts_issued.sum()
