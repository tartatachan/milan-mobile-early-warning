import numpy as np
import pandas as pd
import pytest

from features import build_features, manhattan, choose_peers
from models import fit_scores, seasonal_score


def sample_panel():
    ids = [4950, 4850, 4949, 4951, 5050, 104, 105, 106, 107, 108]
    t = pd.date_range("2013-11-01", periods=440, freq="10min", tz="Europe/Rome")
    rng = np.random.default_rng(31)
    return pd.DataFrame(
        rng.uniform(1, 40, size=(len(t), len(ids))) + np.arange(len(ids)),
        index=t,
        columns=ids,
    )


def test_geometry_and_matching():
    # Adjacent numeric ids on opposite row ends are geographically far apart.
    assert manhattan(100, 101) == 100
    means = pd.Series(
        {4950: 70.0, 4850: 10.0, 4951: 40.0, 101: 39.0, 102: 11.0, 103: 200.0}
    )
    peers = choose_peers(means, [4950], 10)
    assert peers[["neighbor", "distant"]].values.tolist() == [[4850, 102], [4951, 101]]
    assert (peers.distance >= 10).all()


def test_future_changes_preserve_issued_features_and_training_peer_choice():
    panel = sample_panel()
    end, issue = panel.index[280], panel.index[360]
    before, peers_before = build_features(panel, [4950], end)
    changed = panel.copy()
    changed.loc[changed.index > issue] *= 110
    after, peers_after = build_features(changed, [4950], end)
    pd.testing.assert_frame_equal(peers_before, peers_after)
    pd.testing.assert_frame_equal(before.loc[:issue], after.loc[:issue])
    assert len(peers_before) == 4
    assert (
        abs(
            before.loc[(issue, 4950), "local_now"]
            - (
                np.log1p(panel.loc[issue, 4950])
                - np.log1p(panel.loc[panel.index < end, 4950].mean())
            )
        )
        < 1e-6
    )


def test_identical_rows_for_all_model_arms_and_pooled_seasonal_score():
    panel = sample_panel()
    end = panel.index[280]
    X, _ = build_features(panel, [4950], end)
    train_index = X.index[X.index.get_level_values("time") < end]
    pred_index = X.index[X.index.get_level_values("time") >= end][::-1]
    y = pd.Series(
        (np.arange(len(train_index)) % 14 == 0).astype(int), index=train_index
    )
    scored, fitted = fit_scores(X, y, pred_index)
    assert scored.index.equals(pred_index)
    assert list(scored) == ["seasonal", "local", "neighbor", "distant"]
    assert scored.ge(0).all().all() and scored.le(1).all().all()
    assert len(fitted["neighbor"].feature_name_) == len(fitted["distant"].feature_name_)
    assert not any(x.startswith("neighbor_") for x in fitted["local"].feature_name_)
    assert np.allclose(seasonal_score(y, pred_index[::-1])[::-1], scored.seasonal)
    with pytest.raises(ValueError, match="overlap"):
        fit_scores(X, y, train_index)
