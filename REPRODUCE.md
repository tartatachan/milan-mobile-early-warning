# Run the study

The included panel covers November 1–December 31, 2013, in ten-minute intervals. Grid IDs identify areas of the city. The event threshold for each target cell is its November 1–16 activity P95. A forecast issued after the current bin closes gets early credit when the **first** crossing occurs in future bins 3–6.

## Replay and tables

Use Python 3.11. On macOS, install the OpenMP runtime for LightGBM if needed (`brew install libomp`). Run these commands from the repository root.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-stream.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/demo.py
.venv/bin/python scripts/summarize.py --output local-results
.venv/bin/python scripts/benchmark_stream.py --output local-results/latency.json
```

The summary uses the stored out-of-fold probabilities and daily event ledgers. The benchmark replays all eight holiday days from the raw aggregate bins and checks each probability and alert against its saved counterpart. Its timer covers feature updates, inference and alert decisions. File I/O and startup are outside that interval.

## Model fitting and policy evaluation

The [model protocol](research/stage2/PROTOCOL.md) specifies the three rolling development folds, training targets, model settings and spatial matching. The [policy protocol](research/stage3/PROTOCOL.md) specifies outcome maturity, threshold updates and slot accounting. The final eight days were already known from the first evaluation and were used for stress testing.

To replay the existing policies, run the following from `research/` in a disposable copy. The commands rewrite the evaluation tables in that copy.

```sh
../.venv/bin/python -m stage3.run dev
../.venv/bin/python -m stage3.run stress
../.venv/bin/python -m stage3.check_results
```

For a new fit, use a separate copy with empty `research/stage2/results/` and `research/stage3/results/` directories. Run the following from `research/`. Training inputs end at the start of each calibration period. Set the model and alert thresholds before running the stress period.

```sh
../.venv/bin/python -m stage2.run prepare
../.venv/bin/python -m stage2.run trees
../.venv/bin/python stage2/train_neural.py --torch-python ../.venv/bin/python --workers 4
../.venv/bin/python -m stage2.run freeze
../.venv/bin/python -m stage2.run eval-dev
../.venv/bin/python -m stage2.run predict-stress --torch-python ../.venv/bin/python
../.venv/bin/python -m stage2.run eval-stress
../.venv/bin/python -m stage3.run freeze
../.venv/bin/python -m stage3.run dev
../.venv/bin/python -m stage3.run stress
```

The original neural training used NumPy 2.4.6 with the CPU PyTorch version in `research/requirements-tcn.txt`; the tabular code used NumPy 2.2.6. Frozen-weight replay runs in the unified environment above. A fresh fit can have machine-dependent floating-point differences.

The release manifests retain the original study manifest digests alongside the public file hashes. Source formatting, acquisition URLs and descriptions changed for this edition. The signed panel, model and prediction values used in the published comparisons are identical to the source study. To rebuild the four omitted training caches and check them against their original checksums, run `.venv/bin/python scripts/restore_cache.py` from the root.

## Reconstruct the original peak misses and activity shifts

Run from the repository root. Each script reads the included activity panel and December score files. The attribution replay additionally checks every archived TCN alarm against its original cell, issue time, outcome, score and lead time.

```sh
.venv/bin/python research/scripts/stage1_attribution.py --output local-results/stage1
.venv/bin/python research/scripts/stage1_scores.py --output local-results/stage1
.venv/bin/python research/scripts/stage1_drift.py --output local-results/stage1
```

- **Missed warnings.** For December 3–23, the original unguarded fixed threshold gave 97 early hits and 245 false alarms across 1,103 peaks. Replaying the same scores and threshold with a daily 12-slot cap gives 68 and 191. On December 24–31 the capped fixed rule gave 3 early hits and 30 false alarms across 83 peaks. Of 80 early misses, 14 lacked a legal early window, one encountered cooldown, 19 reached the cell’s trailing seven-day 90th score percentile while staying below the absolute cutoff, and 46 stayed below both. The per-event and per-origin CSVs show which windows contributed. The Q85 and Q95 summaries check sensitivity to the chosen percentile.
- **Score drift.** The same frozen model had window AP of 0.15386 and 0.05994 over the two original continuous evaluation periods. The earlier period has 69,367 eligible origins here. The three-fold development table has 69,088 because each fold censors its final six bins.
- **Event drift.** Compare first crossings under the original fixed P95 and a trailing seven-day P95, computed from earlier observations. Among the 24 target cells, the two markers agreed on 783 crossings before the holidays and 47 during the final eight days. The event model always uses its original fixed P95. Spatial correlations in these tables are contemporaneous descriptive statistics.

All 19 generated tables were byte-matched against the original numerical outputs. The reference checksums are in [stage1_tables.sha256](research/stage1_tables.sha256). With the listed dependencies, check the generated folder using `(cd local-results/stage1 && shasum -a 256 -c ../../research/stage1_tables.sha256)`. On systems with GNU Coreutils, use `sha256sum -c` instead. Alert ledgers and daily counts for both intervals are in [followup](research/followup) and [final_week](research/final_week).

### Optional single-cell TCN fit

The first activity file contains the complete 24-day November training window. Prepare the 24-cell array and use the original single-cell training entry point. The output paths below are local.

```sh
mkdir -p local-results/v0
.venv/bin/python research/sequence_model.py prepare --panel research/data/activity.csv.gz --cutoffs research/results/event_thresholds.csv --output local-results/v0/input.npz
.venv/bin/python research/sequence_model.py fit --input local-results/v0/input.npz --model local-results/v0/tcn.pt
```

The prepared input, scaler, first-crossing labels and a forward pass were verified. The fit uses 78,638 labeled training windows, including 5,988 positives. The diagnostics above use the saved probabilities independently of this optional fit.
