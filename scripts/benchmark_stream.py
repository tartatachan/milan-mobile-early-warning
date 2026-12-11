"""Time raw-grid-to-alert CPU replay and compare its decisions with the archive."""

import argparse
import csv
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from zoneinfo import ZoneInfo

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROB_ATOL = 1e-6


def rows(path):
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt", newline="") as file:
        return list(csv.DictReader(file))


def utc(iso):
    return int(datetime.fromisoformat(iso).timestamp())


def timing(durations, mask=None):
    ns = np.asarray(durations, dtype=np.int64)
    if mask is not None:
        ns = ns[mask]
    ms = ns / 1e6
    p50, p95, p99 = np.percentile(ms, [50, 95, 99], method="linear")
    return dict(
        ticks=len(ms),
        mean_ms=float(ms.mean()),
        p50_ms=float(p50),
        p95_ms=float(p95),
        p99_ms=float(p99),
        max_ms=float(ms.max()),
    )


def environment():
    return dict(
        numpy=np.__version__,
        torch=torch.__version__,
        device="cpu",
        torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
    )


def verify_thresholds(directory, fold, arm, ts, decisions):
    schedule = {
        utc(r["time"]): r
        for r in rows(directory / "thresholds.csv")
        if r["arm"] == arm and r["fold"] == fold
    }
    hours = {int(t): v for t, v in zip(ts, decisions) if v.hourly_update}
    if hours.keys() != schedule.keys():
        raise AssertionError("Hourly decision timestamps differ from the archive")
    threshold_error = max(
        abs(v.threshold - float(schedule[t]["threshold"])) for t, v in hours.items()
    )
    if threshold_error > PROB_ATOL:
        raise AssertionError(f"Hourly threshold error {threshold_error:.8g}")
    for t, v in hours.items():
        np.testing.assert_allclose(
            v.tail, float(schedule[t]["tail"]), rtol=1e-12, atol=1e-14
        )
        if v.daily_feedback != bool(schedule[t]["feedback_day"]):
            raise AssertionError("Daily feedback flags differ from the archive")

    return len(hours), threshold_error


def first_high_lags(x, cuts):
    """Identify evaluable origins and the first crossing in their next six bins."""
    valid = np.zeros(x.shape, dtype=bool)
    lead = np.zeros(x.shape, dtype=np.int8)
    win = np.lib.stride_tricks.sliding_window_view(x, 7, axis=0)
    valid[:-6] = np.isfinite(win).all(axis=-1) & (x[:-6] <= cuts)
    high = win[:, :, 1:] > cuts[None, :, None]
    lead[:-6] = np.where(valid[:-6] & high.any(axis=-1), high.argmax(axis=-1) + 1, 0)
    return valid, lead


def verify(research, config, ts, x, cells, cuts, probs, decisions):
    fold, model, arm = [config[k] for k in ("fold", "model", "policy")]
    with np.load(research / f"stage2/results/{fold}/{model}_stress.npz") as baseline:
        np.testing.assert_array_equal(cells, baseline["cells"])
        np.testing.assert_array_equal(ts, baseline["utc_seconds"])
        streamed = np.asarray(probs, dtype=float)
        archived = baseline["scores"].astype(float)
        if streamed.shape != archived.shape or not np.isfinite(streamed).all():
            raise ValueError("Streamed scores must cover every archived bin and cell")
        diff = np.abs(streamed - archived)
    if diff.max() > PROB_ATOL:
        raise AssertionError(f"Probability error {diff.max():.8g} exceeds {PROB_ATOL}")

    directory = research / "stage3/results/stress"
    expected_ledger = {
        (utc(r["bin_start"]), int(r["cell"])): r
        for r in rows(directory / "alerts.csv.gz")
        if r["arm"] == arm and r["fold"] == fold
    }
    issued = {(int(t), int(c)) for t, res in zip(ts, decisions) for c in res.cells}
    if issued != set(expected_ledger) or len(issued) != 80:
        raise AssertionError(
            f"Alert keys differ: {len(issued - set(expected_ledger))} extra, "
            f"{len(set(expected_ledger) - issued)} missing (expected 80)."
        )
    n_hours, threshold_error = verify_thresholds(directory, fold, arm, ts, decisions)

    valid, lead = first_high_lags(x, cuts)
    start, cols = np.where(lead > 0)
    events = len(set(zip(start + lead[start, cols], cols)))
    days = np.array(
        [datetime.fromtimestamp(int(t), ZoneInfo(config["zone"])).date() for t in ts]
    )
    exposure = sum(valid[days == d].any(axis=0).sum() for d in np.unique(days))
    positions = {int(c): i for i, c in enumerate(cells)}
    outcome_counts = {"hit": 0, "false": 0, "censored": 0}
    early = 0
    for timestep, res in enumerate(decisions):
        for c in res.cells:
            j = positions[int(c)]
            at = int(lead[timestep, j])
            status = "hit" if at else ("false" if valid[timestep, j] else "censored")
            outcome_counts[status] += 1
            early += at >= 3
            entry = expected_ledger[(int(ts[timestep]), int(c))]
            if (
                entry["outcome"] != status
                or utc(entry["issued_at"]) != ts[timestep] + 600
            ):
                raise AssertionError(
                    "Alert outcome or issue time differs from its ledger entry"
                )
            if at:
                if (
                    float(entry["lead_minutes"]) != (at - 1) * 10
                    or utc(entry["onset_at"]) != ts[timestep + at]
                ):
                    raise AssertionError(
                        "Lead time or onset differs from its ledger entry"
                    )

    expected = next(
        r
        for r in rows(directory / "metrics.csv")
        if r["arm"] == arm and r["scope"] == fold
    )
    result = dict(
        alerts=len(issued),
        events=events,
        early_hits=early,
        hits=outcome_counts["hit"],
        false_alerts=outcome_counts["false"],
        censored=outcome_counts["censored"],
        grid_days=int(exposure),
        evaluable_origins=int(valid.sum()),
        early_recall=early / events,
        false_alerts_per_grid_day=outcome_counts["false"] / exposure,
    )
    for key, value in result.items():
        np.testing.assert_allclose(value, float(expected[key]), rtol=1e-12)
    return dict(
        probabilities_compared=int(diff.size),
        max_abs_probability_error=float(diff.max()),
        mean_abs_probability_error=float(diff.mean()),
        absolute_probability_tolerance=PROB_ATOL,
        identical_alert_timestamp_cell_keys=True,
        identical_ledger_outcomes=True,
        hourly_thresholds_checked=n_hours,
        max_abs_hourly_threshold_error=threshold_error,
        archived_metrics_reproduced=result,
    )


def benchmark(research, configuration):
    from src.data.panel import read_panel
    from src.features.stream import StreamFeatures
    from src.models.hazard import FrozenHazard
    from src.policy.stream import FeedbackController

    cfg = json.loads(configuration.read_text())
    if (cfg["fold"], cfg["model"], cfg["policy"], cfg["tick_minutes"]) != (
        "holiday",
        "tcn_near_hazard",
        "v3_feedback",
        10,
    ):
        raise ValueError("Config does not identify the frozen deployment")
    if torch.get_num_interop_threads() != cfg["threads"]:
        torch.set_num_interop_threads(cfg["threads"])
    clock, source, values = read_panel(research)
    features = StreamFeatures.from_research(research)
    model = FrozenHazard.from_research(research)
    np.testing.assert_array_equal(source, features.source_ids)
    np.testing.assert_array_equal(model.cells, features.cells)
    if torch.get_num_threads() != cfg["threads"]:
        raise ValueError("PyTorch thread count differs from benchmark configuration")
    raw_columns = {cell: i for i, cell in enumerate(source)}
    positions = np.asarray([raw_columns[cell] for cell in model.cells])
    truth = rows(research / "results/event_thresholds.csv")
    cuts = np.array([float(row["train_p95"]) for row in truth])
    np.testing.assert_array_equal(model.cells, [int(row["cell"]) for row in truth])
    lock = json.loads((research / "stage2/results/freeze.json").read_text())
    static = float.fromhex(lock["threshold_float_hex"][cfg["fold"]][cfg["model"]])
    policy = FeedbackController(model.cells, cuts, static)
    zone = ZoneInfo(cfg["zone"])
    cal_ts, start_ts, end_ts = [
        int(datetime.fromisoformat(cfg[k]).replace(tzinfo=zone).timestamp())
        for k in ("calibration_start", "start", "end_exclusive")
    ]
    cal, start, end = map(int, np.searchsorted(clock, [cal_ts, start_ts, end_ts]))
    np.testing.assert_array_equal(clock[cal:end], np.arange(cal_ts, end_ts, 600))
    prefix = "stage2/results/" + cfg["fold"] + "/" + cfg["model"]
    with np.load(research / (prefix + "_dev.npz")) as historical:
        np.testing.assert_array_equal(historical["utc_seconds"], clock[cal:start])
        np.testing.assert_array_equal(historical["cells"], model.cells)
        policy.calibrate(
            clock[cal:start], values[cal:start][:, positions], historical["scores"]
        )
    # A complete first model window needs a week of telemetry plus 35 prior tokens.
    warm = 1008 + 35
    if start < warm:
        raise ValueError("Insufficient causal telemetry before deployment")
    for i in range(start - warm, start):
        model.push(features.push(int(clock[i]), values[i]))

    scores, decisions, parts, total = [], [], [], []
    for i in range(start, end):
        t0 = perf_counter_ns()
        ts = int(clock[i])
        raw = values[i]
        feature_row = features.push(ts, raw)
        t1 = perf_counter_ns()
        prob = model.push(feature_row)
        t2 = perf_counter_ns()
        action = policy.push(ts, raw[positions], prob)
        t3 = perf_counter_ns()
        parts.append((t1 - t0, t2 - t1, t3 - t2))
        total.append(t3 - t0)
        scores.append(prob)
        decisions.append(action)
    parts = np.array(parts)
    hourly = np.array([v.hourly_update for v in decisions])
    daily = np.array([v.daily_feedback for v in decisions])
    checks = verify(
        research,
        cfg,
        clock[start:end],
        values[start:end][:, positions],
        model.cells,
        cuts,
        scores,
        decisions,
    )
    status = dict(
        clock="perf_counter_ns",
        unit="milliseconds per 225-cell input / 24-target decision",
        percentiles="empirical linear interpolation across the consecutive deployment bins",
        overall=timing(total),
        non_hour_boundary=timing(total, ~hourly),
        hour_boundary=timing(total, hourly),
        daily_feedback_hour=timing(total, daily),
        feature_extraction=timing(parts[:, 0]),
        hazard_inference=timing(parts[:, 1]),
        alert_policy=timing(parts[:, 2]),
        policy_hour_boundary=timing(parts[:, 2], hourly),
    )
    checkpoint = research / f"stage2/results/{cfg['fold']}/models/{cfg['model']}.pt"
    return dict(
        environment=environment(),
        configuration=cfg,
        sampled_input_cells=len(source),
        targets=len(cuts),
        evaluation_bins=end - start,
        days=(end - start) // 144,
        warmup_telemetry_bins=warm,
        calibration_bins=start - cal,
        calibration_initial_tail=policy.p0,
        timing_scope="Per completed bin, from reading an in-memory row through feature extraction, inference, feedback, settlement and alert selection. Loading files, warming history, checking results and writing measurements are outside the timer.",
        historical_calibration="Calibration uses saved predictions from 17–23 December. Each forecast from 24–31 December uses that bin’s raw activity and preceding history.",
        parameter_count=sum(int(p.numel()) for p in model.network.parameters()),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        latency=status,
        parity=checks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, default=ROOT / "research")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deployment.json")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "local-results/latency.json"
    )
    opt = parser.parse_args()
    report = benchmark(opt.research, opt.config)
    opt.output.parent.mkdir(exist_ok=True, parents=True)
    temp = opt.output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(opt.output)
    print(
        json.dumps(
            {"overall": report["latency"]["overall"], "parity": report["parity"]},
            indent=2,
        )
    )
