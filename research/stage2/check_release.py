"""Check the reported contrasts against the prediction ledger, and V0 files against their archive."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from stage2.run import verify_lock
from stage2.study import FOLDS, MODELS, OUT, ROOT, TREE, NEURAL, sha


def load(directory, file):
    return pd.read_csv(directory / file, float_precision="round_trip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v0-archive", type=Path)
    args = parser.parse_args()
    audit = {
        "freeze_sha256": sha(OUT / "freeze.json"),
        "model_arms": len(MODELS),
        "folds": list(FOLDS),
        "checkpoint_count": len(MODELS) * len(FOLDS),
        "scopes": {},
    }
    frozen = verify_lock()
    for directory in ["development", "stress"]:
        folder = OUT / directory
        metrics = load(folder, "metrics.csv")
        contrasts = load(folder, "contrasts.csv")
        records = load(folder, "evaluable_predictions.csv.gz")
        cal = load(folder, "thresholds.csv")
        for row in cal.itertuples():
            assert (
                float(row.threshold).hex()
                == frozen["threshold_float_hex"][row.fold][row.model]
            )
        if records.duplicated(["time", "cell"]).any():
            raise ValueError("Repeated OOF origin")
        for scope, rows in metrics.groupby("scope"):
            frame = (
                records if scope == "pooled_oof" else records.loc[records.fold == scope]
            )
            y = frame.early.astype(bool).to_numpy()
            assert set(rows.model) == set(MODELS)
            assert (
                rows.events.nunique() == 1 and rows.evaluable_origins.eq(len(y)).all()
            )
            losses = {}
            for row in rows.itertuples():
                probs = frame[row.model].to_numpy()
                np.testing.assert_allclose(
                    average_precision_score(y, probs), row.AP, atol=1e-12
                )
                p = np.clip(probs, 1e-6, 1 - 1e-6)
                # The evaluation accumulates the native probability dtype. Neural output is float32.
                losses[row.model] = np.where(y, -np.log2(p), -np.log2(1 - p)).mean()
                np.testing.assert_allclose(
                    losses[row.model], row.logloss_bits, atol=2e-8
                )
                assert (
                    row.max_daily_false_alerts <= 12
                    and row.false_alerts_per_grid_day <= 0.5
                )
            for pair in contrasts.query(
                "scope==@scope and metric=='net_information_bits'"
            ).itertuples():
                np.testing.assert_allclose(
                    losses[pair.model_b] - losses[pair.model_a], pair.delta, atol=4e-8
                )
                assert pair.valid_replicates == 4000
            audit["scopes"][scope] = {
                "windows": len(frame),
                "early_windows": int(y.sum()),
                "events": int(rows.events.iloc[0]),
                "models_checked": len(rows),
            }
    if args.v0_archive:
        with zipfile.ZipFile(args.v0_archive) as archive:
            n = 0
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                path = Path(entry.filename).relative_to("milan-peak-pilot")
                if hashlib.sha256(archive.read(entry)).hexdigest() != sha(ROOT / path):
                    raise ValueError(f"Archived baseline changed: {path}")
                n += 1
        audit["archived_v0_files_verified"] = n
    (OUT / "release_checks.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
