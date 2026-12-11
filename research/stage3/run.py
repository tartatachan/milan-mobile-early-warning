"""Lock the Stage 3 design and replay all policies using the same decision clock."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage2 import study
from stage2.eval_stage2 import digest
from stage2.run import predictions, verify_lock
from stage3.policy import replay
from stage3.eval import assess, write_results

ROOT = study.ROOT
OUT = ROOT / "stage3/results"
LOCK = OUT / "freeze.json"
DESIGN = [
    "stage3/PROTOCOL.md",
    "stage3/run.py",
    "stage3/policy.py",
    "stage3/eval.py",
    "stage2/results/freeze.json",
    "stage2/results/development/thresholds.csv",
    "stage2/results/stress/thresholds.csv",
    "stage2/eval_stage2.py",
    "stage2/run.py",
    "evaluation.py",
    "budget_guard.py",
    "results/event_thresholds.csv",
    "followup/thresholds.csv",
    "followup/scores.csv.gz",
    "final_week/audit.json",
    "final_week/run.json",
    "final_week/metrics.csv",
]
HAZARD = "tcn_near_hazard"
ARMS = {
    "v2_fixed": (HAZARD, "fixed"),
    "v3_quantile": (HAZARD, "quantile"),
    "v3_feedback": (HAZARD, "feedback"),
    "rolling_calendar": ("calendar", "fixed"),
    "calendar_feedback": ("calendar", "feedback"),
    "v0_fixed": ("archived_tcn", "fixed"),
    "calendar_fixed": ("archived_calendar", "fixed"),
}


def verify():
    lock = json.loads(LOCK.read_text())
    for name, expected in lock["files"].items():
        if study.sha(ROOT / name) != expected:
            raise ValueError(f"Changed locked input: {name}")
    return lock


def freeze():
    if LOCK.exists():
        verify()
        return
    if any((OUT / s / "metrics.csv").exists() for s in ("development", "stress")):
        raise RuntimeError("Scored Stage 3 output predates this lock")
    verify_lock()
    ref = json.loads((ROOT / "final_week/audit.json").read_text())
    assert ref["verified"]
    design = {f: study.sha(ROOT / f) for f in DESIGN}
    lock = dict(
        files=design,
        holiday_expected_sha256={
            path: ref["sha256"][path]
            for path in ["data/final_week/activity.csv.gz", "final_week/scores.csv.gz"]
        },
        arms=ARMS,
        fold_boundaries=study.FOLDS,
        seed=study.SEED,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    with LOCK.open("x") as handle:
        json.dump(lock, handle, indent=2)
        handle.write("\n")


def legacy(stress):
    paths = [ROOT / "followup/scores.csv.gz"]
    if stress:
        paths.append(ROOT / "final_week/scores.csv.gz")
    pieces = []
    for path in paths:
        table = pd.read_csv(
            path,
            usecols=["time", "cell", "tcn", "calendar"],
            float_precision="round_trip",
        )
        table.time = pd.to_datetime(table.time, utc=True).dt.tz_convert(study.TZ)
        pieces.append(table.set_index(["time", "cell"], verify_integrity=True))
    table = pd.concat(pieces, verify_integrity=True)
    levels = pd.read_csv(ROOT / "followup/thresholds.csv", float_precision="round_trip")
    fixed = levels.loc[levels.policy.eq("fixed")].groupby("model").threshold
    if not (fixed.nunique() == 1).all():
        raise ValueError("Archived fixed threshold changed within original deployment")
    return (
        {"archived_" + n: table[n].unstack("cell") for n in ("tcn", "calendar")},
        {"archived_" + n: float(fixed.first()[n]) for n in ("tcn", "calendar")},
    )


def score_frames(fold, archival_scores, archival_thresholds, stress, levels):
    cal, start, end = map(study.timestamp, study.FOLDS[fold])
    idx = pd.date_range(cal, end, freq="10min", inclusive="left")
    warm = predictions(fold, "dev")
    future = predictions(fold, "stress") if stress else None
    path = study.OUT / ("stress" if stress else "development") / "thresholds.csv"
    stamps = (
        pd.read_csv(path, float_precision="round_trip")
        .query("fold==@fold")
        .set_index("model")
    )
    frames, thresholds = {}, {}
    for key in (HAZARD, "calendar"):
        frame = (
            pd.concat((warm[key], future[key]), verify_integrity=True)
            if stress
            else warm[key]
        )
        frames[key] = frame.loc[idx, levels.index]
        record = stamps.loc[key]
        assert digest(frames[key].loc[idx < start]) == record.cal_probability_sha256
        assert digest(frames[key].loc[idx >= start]) == record.test_probability_sha256
        thresholds[key] = float(record.threshold)
    for key, archived in archival_scores.items():
        frames[key] = archived.loc[idx, levels.index]
        thresholds[key] = archival_thresholds[key]
    return idx, start, frames, thresholds


def run(stress):
    lock = verify()
    if stress:
        for name, expected in lock["holiday_expected_sha256"].items():
            if study.sha(ROOT / name) != expected:
                raise ValueError(f"Stress snapshot differs from V0: {name}")
    levels = study.cutoffs()
    activity = study.panel(stress).loc[:, levels.index]
    archives, archived_levels = legacy(stress)
    folds = ["holiday"] if stress else ["fold1", "fold2", "fold3"]
    schedules, runs = [], []
    group = "stress" if stress else "development"
    location = OUT / group
    location.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        idx, start, frames, thresholds = score_frames(
            fold, archives, archived_levels, stress, levels
        )
        act = activity.loc[idx]
        for arm, (key, mode) in ARMS.items():
            p = frames[key]
            flags, hourly = replay(act, p, levels, start, thresholds[key], mode)
            test = act.loc[idx >= start]
            run_result = assess(fold, arm, test, levels, p.loc[test.index], flags)
            runs.append(run_result)
            schedules.append(hourly.assign(arm=arm, fold=fold))
    pd.concat(schedules, ignore_index=True).to_csv(
        location / "thresholds.csv", index=False, float_format="%.17g"
    )
    write_results(runs, location)
    verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "dev", "stress"])
    step = parser.parse_args().phase
    if step == "freeze":
        freeze()
    else:
        run(stress=step == "stress")


if __name__ == "__main__":
    main()
