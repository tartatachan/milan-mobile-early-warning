"""Reproduce Stage 2 in order. Read holiday data only after the freeze has been verified."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from alarm_policy import fit_threshold
from evaluation import make_targets
from stage2.eval_stage2 import evaluate_fold, write_evaluation
from stage2.study import (
    ROOT,
    OUT,
    TZ,
    SEED,
    FOLDS,
    TREE,
    NEURAL,
    MODELS,
    CONTRASTS,
    sha,
    prepare,
    timestamp,
    cutoffs,
    panel,
)
from stage2 import tree

LOCK = OUT / "freeze.json"


def predictions(fold, partition):
    start, release, end = FOLDS[fold]
    if partition == "stress":
        if fold != "holiday":
            raise ValueError(fold)
        start = release
    elif partition == "dev" and fold == "holiday":
        end = release
    elif partition != "dev":
        raise ValueError(partition)
    idx = pd.date_range(
        timestamp(start), timestamp(end), inclusive="left", freq="10min"
    )
    cell = cutoffs().index
    all_scores = {}

    def read(path, keys):
        with np.load(path) as archive:
            np.testing.assert_array_equal(archive["utc_seconds"], idx.as_unit("s").asi8)
            np.testing.assert_array_equal(archive["cells"], cell)
            for model, key in keys.items():
                values = archive[key]
                if (
                    not np.isfinite(values).all()
                    or values.min() < 0
                    or values.max() > 1
                ):
                    raise ValueError(f"Invalid probability: {path} {key}")
                all_scores[model] = pd.DataFrame(values, index=idx, columns=cell)

    read(OUT / fold / f"tree_{partition}.npz", {k: k for k in TREE})
    for model in NEURAL:
        read(OUT / fold / f"{model}_{partition}.npz", {model: "scores"})
    return all_scores


def locked_paths():
    files = [
        ROOT / f
        for f in (
            "models.py",
            "features.py",
            "evaluation.py",
            "budget_guard.py",
            "alarm_policy.py",
            "audit_followup.py",
            "results/event_thresholds.csv",
            "data/manifest.json",
            "data/extension/manifest.json",
            "data/activity.csv.gz",
            "data/extension/activity.csv.gz",
            "requirements.txt",
            "stage2/PROTOCOL.md",
            "stage2/features.py",
            "stage2/study.py",
            "stage2/tree.py",
            "stage2/neural.py",
            "stage2/eval_stage2.py",
            "stage2/run.py",
            "stage2/train_neural.py",
            "stage2/results/peer_matching.csv",
        )
    ]
    for fold in FOLDS:
        base = OUT / fold
        files.extend(
            [
                base / "models/calendar.csv.gz",
                base / "tree_dev.npz",
                OUT / "cache" / f"{fold}_fit.npz",
            ]
        )
        files.extend(
            base / "models" / f"{model}.txt" for model in TREE if model != "calendar"
        )
        files.extend(base / "models" / f"{model}.pt" for model in NEURAL)
        files.extend(base / f"{model}_dev.npz" for model in NEURAL)
    return files


def verify_lock():
    manifest = json.loads(LOCK.read_text())
    for name, expected in manifest["sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    return manifest


def freeze():
    if LOCK.exists():
        verify_lock()
        return
    if (OUT / "cache/stress.npz").exists():
        raise RuntimeError("A stress feature cache already exists for this run")
    levels = cutoffs()
    activity = panel().loc[:, levels.index]
    thresholds = {}
    for fold, (start, end, _) in FOLDS.items():
        cal = activity.loc[
            (activity.index >= timestamp(start)) & (activity.index < timestamp(end))
        ]
        peers = predictions(fold, "dev")
        y = make_targets(cal, levels)
        thresholds[fold] = {
            k: float(fit_threshold(v.loc[cal.index], y, budget=0.5)).hex()
            for k, v in peers.items()
        }
    result = dict(
        protocol="stage2/PROTOCOL.md",
        folders=FOLDS,
        seed=SEED,
        threshold_float_hex=thresholds,
        sha256={str(p.relative_to(ROOT)): sha(p) for p in locked_paths()},
    )
    with LOCK.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    verify_lock()


def deploy_stress(python):
    verify_lock()
    path = prepare(True)
    _, start, end = FOLDS["holiday"]
    base = OUT / "holiday"
    tree.predict_all(path, "holiday", start, end, base / "tree_stress.npz")

    def infer(model):
        env = os.environ | {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        subprocess.run(
            [
                python,
                "stage2/neural.py",
                "predict",
                "--input",
                str(path),
                "--model",
                str(base / "models" / (model + ".pt")),
                "--start",
                start,
                "--end",
                end,
                "--output",
                str(base / (model + "_stress.npz")),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(infer, NEURAL))
    verify_lock()


def evaluate(stress):
    manifest = verify_lock()
    data, levels = panel(stress), cutoffs()
    selection = ["holiday"] if stress else [fold for fold in FOLDS if fold != "holiday"]
    runs = []
    for fold in selection:
        scores = predictions(fold, "dev")
        if stress:
            late = predictions(fold, "stress")
            scores = {
                name: pd.concat((scores[name], late[name]), verify_integrity=True)
                for name in MODELS
            }
        run = evaluate_fold(
            fold,
            data,
            levels,
            scores,
            *FOLDS[fold],
            group="stress" if stress else "preholiday",
        )
        locked = manifest["threshold_float_hex"][fold]
        for row in run.thresholds.itertuples():
            if float(row.threshold).hex() != locked[row.model]:
                raise ValueError(f"Threshold changed for {fold} {row.model}")
        runs.append(run)
    write_evaluation(
        runs,
        OUT / ("stress" if stress else "development"),
        CONTRASTS,
        n_boot=4000,
        seed=SEED,
    )
    verify_lock()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=[
            "prepare",
            "trees",
            "freeze",
            "eval-dev",
            "predict-stress",
            "eval-stress",
        ],
    )
    parser.add_argument("--torch-python", default=sys.executable)
    args = parser.parse_args()
    if args.phase in ("prepare", "trees") and LOCK.exists():
        parser.error(
            "For a fresh fit, use a separate checkout or move the prior stage2/results run."
        )
    if args.phase == "prepare":
        prepare(False)
    elif args.phase == "trees":
        for fold, (cal, release, end) in FOLDS.items():
            tree.fit_all(OUT / "cache" / f"{fold}_fit.npz", fold)
            tree.predict_all(
                OUT / "cache/development.npz",
                fold,
                cal,
                release if fold == "holiday" else end,
                OUT / fold / "tree_dev.npz",
            )
    elif args.phase == "freeze":
        freeze()
    elif args.phase == "predict-stress":
        deploy_stress(args.torch_python)
    else:
        evaluate(args.phase == "eval-stress")


if __name__ == "__main__":
    main()
