import numpy as np
import pandas as pd
import pytest

from stage3.eval import assess, write_results


def clock():
    t = pd.date_range("2013-11-01", periods=2 * 144, tz="Europe/Rome", freq="10min")
    x = pd.DataFrame(0.0, index=t, columns=np.arange(24))
    cutoff = pd.Series(1.0, index=x.columns)
    probs = pd.DataFrame(0.1, index=t, columns=x.columns)
    flags = pd.DataFrame(False, index=t, columns=x.columns)
    return x, cutoff, probs, flags


def test_invalid_flags_even_when_daily_final_counts_ok():
    x, cut, p, flags = clock()
    # No false alerts: all eventually hit. But booking 13 at one moment is illegal.
    flags.iloc[10, :13] = True
    x.iloc[13, :13] = 2.0
    with pytest.raises(AssertionError, match="reservations exceeded"):
        assess("a", "v3_feedback", x, cut, p, flags)
    x, cut, p, flags = clock()
    flags.iloc[[10, 15], 0] = True
    with pytest.raises(AssertionError, match="cooldown"):
        assess("a", "v3_feedback", x, cut, p, flags)


def test_midnight_cooldown_refund_and_paired_ap(tmp_path):
    x, cut, p, flags = clock()
    flags.iloc[143, :12] = True
    x.iloc[146, 0] = 2.0
    flags.iloc[144, 12:] = True
    # This event is charged to its onset day; the decision belongs to the
    # previous bin-start date and had lead 20 minutes from the midnight issue.
    p.iloc[143, 0] = 0.91
    case = assess("a", "v3_feedback", x, cut, p, flags)
    assert (
        case.daily.iloc[0].alerts_issued == 12 and case.daily.iloc[0].false_alerts == 11
    )
    assert (
        case.daily.iloc[1].alerts_issued == 12 and case.daily.iloc[1].false_alerts == 12
    )
    assert case.daily.iloc[1].hits_at_least_20min_before_start == 1
    alt = flags.copy()
    alt.iloc[143, 0] = False
    other = assess("a", "v2_fixed", x, cut, p, alt)
    m, c = write_results([case, other], tmp_path, n_boot=24)
    assert m.set_index("arm").loc["v3_feedback", "early_hits"] == 1
    assert len(pd.read_csv(tmp_path / "alerts.csv.gz")) == 47
    d = c.set_index("metric")
    assert d.loc["early_hits", "delta"] == 1
    assert np.all(d.loc["AP", ["delta", "lo95", "hi95"]].values == 0)
    altered = p.copy()
    altered.iloc[-1, 0] = 0.12  # change at an unevaluable terminal origin
    bad = assess("a", "v2_fixed", x, cut, altered, alt)
    with pytest.raises(ValueError, match="Frozen score"):
        write_results([case, bad], tmp_path, n_boot=8)
