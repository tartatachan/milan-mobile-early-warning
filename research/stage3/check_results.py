"""Reconcile Stage 3 fixed decisions with both prior releases and compare the quantile ablation."""

import json
import numpy as np
import pandas as pd

from stage2.eval_stage2 import block_weights
from stage3.run import ROOT, OUT, verify
from stage2.study import SEED, sha


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def main():
    verify()
    checks = {"freeze_sha256": sha(OUT / "freeze.json"), "periods": {}}
    extra = []
    fields = {
        "AP": "AP",
        "early_hits": "early_event_hits",
        "false_alerts": "false_alerts",
        "events": "events",
        "grid_days": "grid_days",
        "evaluable_origins": "evaluable_origins",
    }
    for section in ["development", "stress"]:
        loc = OUT / section
        current = read(loc / "metrics.csv")
        previous = read(ROOT / "stage2/results" / section / "metrics.csv")
        dag = read(loc / "daily.csv")
        for record in current.query(
            "arm in ['v2_fixed','rolling_calendar']"
        ).itertuples():
            source = "tcn_near_hazard" if record.arm == "v2_fixed" else "calendar"
            other = previous.loc[
                (previous.scope == record.scope) & (previous.model == source)
            ].iloc[0]
            for a, b in fields.items():
                np.testing.assert_allclose(
                    getattr(record, a), other[b], atol=1e-12, rtol=0
                )
        assert (dag.grid_days == 24).all() and (dag.false_alerts <= 12).all()
        for scope, rows in current.groupby("scope"):
            for family in [
                ["v2_fixed", "v3_quantile", "v3_feedback"],
                ["rolling_calendar", "calendar_feedback"],
            ]:
                assert rows[rows.arm.isin(family)].AP.nunique() == 1
            long = dag if scope == "pooled_oof" else dag.loc[dag.fold == scope]
            x = long[long.arm == "v3_quantile"].set_index(["fold", "date"]).sort_index()
            z = long[long.arm == "v2_fixed"].set_index(["fold", "date"]).sort_index()
            assert x.index.equals(z.index)
            w = block_weights(
                x.groupby(level="fold", sort=False).size().tolist(), 4000, SEED
            )
            for metric, num, den in [
                ("early_recall", "hits_at_least_20min_before_start", "events"),
                ("false_alerts_per_grid_day", "false_alerts", "grid_days"),
            ]:
                dist = (w @ (x[num] - z[num]).to_numpy()) / (w @ x[den].to_numpy())
                lo, hi = np.quantile(dist[1:], [0.025, 0.975])
                extra.append(
                    dict(
                        scope=scope,
                        metric=metric,
                        quantile_minus_fixed=dist[0],
                        lo95=lo,
                        hi95=hi,
                    )
                )
        if section == "stress":
            old = (
                read(ROOT / "final_week/metrics.csv")
                .query("policy=='guarded'")
                .set_index("model")
            )
            for a, b in [("v0_fixed", "tcn"), ("calendar_fixed", "calendar")]:
                row = current.loc[current.arm == a].iloc[0]
                for first, second in [
                    ("AP", "early_window_AP"),
                    ("early_hits", "hits_at_least_20min_before_start"),
                    ("events", "events"),
                    ("false_alerts", "false_alerts"),
                    ("alerts", "alerts_issued"),
                ]:
                    np.testing.assert_allclose(
                        row[first], old.loc[b, second], atol=1e-12, rtol=0
                    )
        checks["periods"][section] = dict(
            arm_count=int(current.arm.nunique()),
            fold_count=int(dag.fold.nunique()),
            grid_days_per_date=24,
            archived_continuity=True,
        )
    (OUT / "release_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    pd.DataFrame(extra).to_csv(OUT / "quantile_vs_fixed.csv", index=False)


if __name__ == "__main__":
    main()
