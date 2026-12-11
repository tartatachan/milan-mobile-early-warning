from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import choose_threshold, evaluate, make_targets, paired_bootstrap


def frame(values, start="2013-12-12 00:00"):
    return pd.DataFrame(
        {"A": values}, index=pd.date_range(start, periods=len(values), freq="10min")
    )


def cutoff():
    return pd.Series({"A": 1.0})


def test_sustained_spike_future_only_and_covered_hours():
    x = frame([0, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 0, 0])
    targets = make_targets(x, cutoff(), horizon=3)
    assert np.where(targets.observed_onsets[:, 0])[0].tolist() == [3, 7]
    assert targets.labels.A.iloc[:3].tolist() == [1.0, 1.0, 1.0]
    assert targets.labels.A.iloc[3:5].isna().all()
    assert targets.labels.A.iloc[-3:].isna().all()
    s = frame([0.9, 0.9, 0.9, 0, 0, 0.9, 0.9, 0, 0, 0.9, 0, 0, 0])
    m, _ = evaluate(s, targets, 0.8)
    assert (m["events"], m["hits"], m["false_alerts"], m["median_lead_minutes"]) == (
        2,
        2,
        1,
        25.0,
    )
    assert (
        m["median_lead_to_onset_start_minutes"],
        m["hits_at_least_10min_before_start"],
        m["hits_at_least_20min_before_start"],
    ) == (15.0, 2, 1)
    assert m["recall_at_least_20min_before_start"] == 0.5
    assert m["evaluable_grid_hours"] == pytest.approx(m["evaluable_origins"] / 6)


def test_censored_alarm_consumes_refractory_and_endpoint_is_unknown():
    x = frame([0, np.nan, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0])
    targets = make_targets(x, cutoff(), horizon=6)
    s = frame([0.9, 0, 0.9, 0.9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.9])
    m, _ = evaluate(s, targets, 0.8)
    assert (m["events"], m["hits"], m["unscorable_alerts"], m["alerts_issued"]) == (
        1,
        0,
        2,
        2,
    )
    assert m["false_alerts"] == 0
    assert np.isnan(m["median_lead_minutes"])


def test_precursors_and_endpoints_are_clipped_to_split():
    x = frame([2, 2, 0, 0, 2, 0, 0, 0, 0, 0, 2, 2])
    t = make_targets(x, cutoff(), horizon=3)
    assert t.observed_onsets[0, 0] == False
    s = frame([0, 0, 0.9, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    s.iloc[7:] = np.nan
    m, _ = evaluate(s, t, 0.5)
    assert (m["observed_onsets"], m["events"], m["hits"]) == (2, 1, 1)


def test_threshold_selection_matches_exhaustive_counting_at_same_budget():
    rng = np.random.default_rng(52)
    x = frame(rng.choice([0, 2], size=500, p=[0.94, 0.06]))
    t = make_targets(x, cutoff(), horizon=6)
    s = frame(rng.integers(0, 10, 500) / 10)
    # Deliberately include ties and an unscored tail; compare by hand-scanned thresholds.
    budget = 2.0
    threshold = choose_threshold(s, t, budget)
    candidates = [
        np.inf,
        *np.unique(np.quantile(s.A[t.labels.A.notna()], np.linspace(0, 1, 201))),
    ]
    ranked = []
    for th in candidates:
        metrics, _ = evaluate(s, t, th)
        if metrics["false_alerts_per_grid_day"] <= budget:
            ranked.append((metrics["hits"], -metrics["false_alerts"], th))
    assert threshold == max(ranked)[2]
    constant = frame(np.zeros(len(x)))
    assert np.isinf(choose_threshold(constant, t, budget=0.0))


def test_daily_pairing_with_cross_midnight_matched_events():
    x = frame([0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0], "2013-12-10 23:30")
    s = x.copy() * 0
    s.iloc[1] = 1.0
    t = make_targets(x, cutoff(), horizon=4)
    _, a = evaluate(s, t, 0.9)
    _, b = evaluate(s, t, np.inf)
    assert a["alerts_issued"].tolist() == [1, 0]
    assert a["hits"].tolist() == [0, 1]
    assert a["events"].tolist() == [0, 1]
    assert paired_bootstrap(a, b)["delta_recall"] == 1
    with pytest.raises(ValueError, match="common scoring"):
        paired_bootstrap(a, b.assign(events=2))


def test_tied_values_and_missing_predecessor_are_not_new_peaks():
    x = frame([1, 1, 2, 2, np.nan, 2, 0, 2, 0, 0, 0, 0, 0])
    t = make_targets(x, cutoff(), horizon=2)
    assert np.where(t.observed_onsets[:, 0])[0].tolist() == [2, 7]
    assert np.isnan(t.labels.A.iloc[4])
    assert t.labels.A.iloc[6] == 1.0
    with pytest.raises(ValueError, match="consecutive"):
        make_targets(x.drop(x.index[3]), cutoff(), horizon=2)
