"""Fit all fixed Stage 2 neural arms and write development predictions (through 23 December)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from study import FIT_START, FOLDS, NEURAL, OUT, ROOT


def run(fold, name, python):
    _, arm, objective = name.split("_")
    fit_end, test_start, test_end = FOLDS[fold]
    prediction_end = test_start if fold == "holiday" else test_end
    cache = OUT / "cache"
    model = OUT / fold / "models" / f"{name}.pt"
    output = OUT / fold / f"{name}_dev.npz"
    logs = OUT / fold / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cli = [python, str(ROOT / "stage2/neural.py")]
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    with (logs / f"{name}.log").open("w") as log:
        subprocess.run(
            cli
            + [
                "fit",
                "--input",
                str(cache / f"{fold}_fit.npz"),
                "--model",
                str(model),
                "--fit-start",
                FIT_START,
                "--fit-end",
                fit_end,
                "--arm",
                arm,
                "--objective",
                objective,
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
        subprocess.run(
            cli
            + [
                "predict",
                "--input",
                str(cache / "development.npz"),
                "--model",
                str(model),
                "--start",
                fit_end,
                "--end",
                prediction_end,
                "--output",
                str(output),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(f"finished {fold}/{name} through {prediction_end} exclusive", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--torch-python", default=sys.executable)
    args = parser.parse_args()
    jobs = [(fold, name) for fold in FOLDS for name in NEURAL]
    with ThreadPoolExecutor(args.workers) as pool:
        tasks = [pool.submit(run, fold, name, args.torch_python) for fold, name in jobs]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
