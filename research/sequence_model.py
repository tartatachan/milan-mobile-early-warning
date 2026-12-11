"""Causal TCN comparator for the Milan 20-minute early-warning task."""

import argparse
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROME = ZoneInfo("Europe/Rome")
FIRST = int(datetime(2013, 11, 1, tzinfo=ROME).timestamp())
CUTOFF = int(datetime(2013, 11, 25, tzinfo=ROME).timestamp())
STOP = int(datetime(2013, 12, 24, tzinfo=ROME).timestamp())
SEED = 20261210
WINDOW = 36
BATCH = 512
EPOCHS = 8
WIDTH = 12
LAGS = (144, 1008)


def read_input(path):
    with np.load(path, allow_pickle=False) as data:
        activity = data["activity"].astype(np.float64)
        cells = data["cells"]
        times = data["utc_seconds"]
        cutoffs = data["cutoffs"].astype(np.float64)
    if times.ndim != 1 or not np.issubdtype(times.dtype, np.integer):
        raise ValueError(
            "utc_seconds must be integer Unix seconds for ten-minute bin starts"
        )
    if not len(times) or times[0] != FIRST or not np.all(np.diff(times) == 600):
        raise ValueError(
            "panel must start on 1 November and be a continuous ten-minute grid"
        )
    if cells.ndim != 1 or not np.issubdtype(cells.dtype, np.integer) or not len(cells):
        raise ValueError("cells must be an integer vector")
    if len(set(cells)) != len(cells) or np.any((cells < 1) | (cells > 10000)):
        raise ValueError("invalid grid identifiers")
    if activity.shape != (len(times), len(cells)) or cutoffs.shape != cells.shape:
        raise ValueError("activity, times, cells and cutoffs must align")
    if (
        np.isinf(activity).any()
        or (activity < 0).any()
        or not np.isfinite(cutoffs).all()
    ):
        raise ValueError("invalid activity or event cutoff")
    return activity, cells, times, cutoffs


def onset_labels(activity, cutoffs):
    """First future high must occur at lag 3..6, with current low and all six bins known."""
    labels = np.full(activity.shape, np.nan, dtype=np.float32)
    if len(activity) <= 6:
        return labels
    future = np.stack(
        [activity[k : len(activity) - 6 + k] for k in range(1, 7)], axis=-1
    )
    current = activity[:-6]
    eligible = (
        np.isfinite(current) & (current <= cutoffs) & np.isfinite(future).all(axis=-1)
    )
    high = future > cutoffs[None, :, None]
    early_warning = ~high[:, :, :2].any(axis=-1) & high[:, :, 2:].any(axis=-1)
    labels[:-6] = np.where(eligible, early_warning, np.nan)
    return labels


def fit_scaler(activity):
    center = np.log1p(np.nanmean(activity, axis=0))
    scale = np.nanstd(np.log1p(activity), axis=0)
    if not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise ValueError("each target needs nonmissing training history")
    scale[scale < 1e-6] = 1.0
    return center, scale


def feature_views(activity, times, center, scale):
    """Return read-only [time, cell, channel, lookback] windows and aligned auxiliary features."""
    known = np.isfinite(activity)
    level = np.where(known, (np.log1p(activity) - center) / scale, 0.0)
    local = [datetime.fromtimestamp(int(t), ROME) for t in times]
    minute = np.array([x.hour * 60 + x.minute for x in local])
    phase = minute * (2 * np.pi / 1440)
    weekday = np.array([x.weekday() for x in local]) / 6.0
    tokens = np.empty((*activity.shape, 5), dtype=np.float32)
    tokens[:, :, 0] = level
    tokens[:, :, 1] = known
    tokens[:, :, 2] = np.sin(phase)[:, None]
    tokens[:, :, 3] = np.cos(phase)[:, None]
    tokens[:, :, 4] = weekday[:, None]
    padded = np.pad(tokens, [(WINDOW - 1, 0), (0, 0), (0, 0)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=0)
    aux = np.zeros((*activity.shape, 5), dtype=np.float32)
    for i, lag in enumerate(LAGS):
        aux[lag:, :, 2 * i] = level[:-lag]
        aux[lag:, :, 2 * i + 1] = known[:-lag]
    aux[:, :, -1] = (center - center.mean()) / max(float(center.std()), 1e-6)
    return windows, aux


class CausalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.left = 2 * dilation
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=dilation)

    def forward(self, x):
        return F.relu(x + self.conv(F.pad(x, (self.left, 0))))


class SequenceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(5, WIDTH, 1)
        self.blocks = nn.Sequential(*(CausalBlock(d) for d in (1, 2, 4, 8, 16)))
        self.readout = nn.Sequential(
            nn.Linear(WIDTH + 5, WIDTH), nn.ReLU(), nn.Linear(WIDTH, 1)
        )

    def forward(self, windows, aux):
        history = self.blocks(F.relu(self.input(windows)))[:, :, -1]
        return self.readout(torch.cat((history, aux), dim=1)).squeeze(1)


def tensors(windows, aux, row, col):
    x = torch.from_numpy(np.ascontiguousarray(windows[row, col]))
    a = torch.from_numpy(np.ascontiguousarray(aux[row, col]))
    return x, a


def configure_cpu():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def fit(data_path, model_path):
    configure_cpu()
    activity, cells, times, cutoffs = read_input(data_path)
    keep = times < CUTOFF
    if times[keep][-1] + 600 != CUTOFF:
        raise ValueError("training requires all 24 training days")
    activity, times = activity[keep], times[keep]
    center, scale = fit_scaler(activity)
    windows, aux = feature_views(activity, times, center, scale)
    labels = onset_labels(activity, cutoffs)
    row, col = np.where(np.isfinite(labels))
    x, a = tensors(windows, aux, row, col)
    y = torch.from_numpy(labels[row, col])
    if not len(y) or y.min() == y.max():
        raise ValueError("no usable two-class training sample")
    model = SequenceModel()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    for epoch in range(EPOCHS):
        total = 0.0
        for batch in torch.randperm(len(y)).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(
                model(x[batch], a[batch]), y[batch]
            )
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        print(
            f"epoch {epoch + 1}/{EPOCHS} training BCE {total / len(y):.7f}", flush=True
        )
    torch.save(
        dict(
            weights=model.state_dict(),
            centers=center.tolist(),
            scales=scale.tolist(),
            cells=cells.tolist(),
            cutoffs=cutoffs.tolist(),
            seed=SEED,
            epochs=EPOCHS,
            torch_version=str(torch.__version__),
            train_until_exclusive=CUTOFF,
            sample_count=len(y),
            positive_count=int(y.sum().item()),
        ),
        model_path,
    )


@torch.inference_mode()
def predict(data_path, model_path, out_path, until_exclusive=None):
    activity, cells, times, cutoffs = read_input(data_path)
    stop = STOP
    if until_exclusive is not None:
        end_date = date.fromisoformat(until_exclusive)
        stop = int(datetime.combine(end_date, time.min, ROME).timestamp())
        if not CUTOFF < stop <= times[-1] + 600:
            raise ValueError(
                "explicit end must follow 25 November and lie within the supplied panel"
            )
    keep = times < stop
    times, activity = times[keep], activity[keep]
    checkpoint = torch.load(model_path, weights_only=True, map_location="cpu")
    if not np.array_equal(cells, checkpoint["cells"]) or not np.array_equal(
        cutoffs, checkpoint["cutoffs"]
    ):
        raise ValueError("cells or event cutoffs differ from training")
    center = np.array(checkpoint["centers"])
    scale = np.array(checkpoint["scales"])
    windows, aux = feature_views(activity, times, center, scale)
    configure_cpu()
    model = SequenceModel().eval()
    model.load_state_dict(checkpoint["weights"])
    times_out = np.flatnonzero(times >= CUTOFF)
    flat = np.arange(len(times_out) * len(cells))
    scores = np.empty(len(flat), dtype=np.float32)
    # Retain the original last batch shape when appending a later prediction period.
    original_size = np.searchsorted(times[times_out], STOP) * len(cells)
    for period in (flat[:original_size], flat[original_size:]):
        for start in range(0, len(period), BATCH):
            idx = period[start : start + BATCH]
            row = times_out[idx // len(cells)]
            col = idx % len(cells)
            scores[idx] = torch.sigmoid(model(*tensors(windows, aux, row, col))).numpy()
    scores = scores.reshape(len(times_out), len(cells))
    np.savez_compressed(
        out_path, scores=scores, utc_seconds=times[times_out], cells=cells
    )
    print(f"wrote {scores.shape} chronological probabilities", flush=True)


def prepare(panel_path, cutoff_path, output):
    import pandas as pd

    thresholds = pd.read_csv(
        cutoff_path, index_col="cell", float_precision="round_trip"
    )["train_p95"]
    cells = thresholds.index.to_numpy(dtype=np.int64)
    panel = pd.read_csv(panel_path, index_col=0)
    panel.columns = panel.columns.astype(int)
    clock = pd.to_datetime(panel.index, utc=True)
    times = np.asarray([int(t.timestamp()) for t in clock], dtype=np.int64)
    np.savez_compressed(
        output,
        activity=panel.loc[:, cells].to_numpy(dtype=np.float64),
        utc_seconds=times,
        cells=cells,
        cutoffs=thresholds.to_numpy(dtype=np.float64),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--panel", type=Path, required=True)
    prep.add_argument("--cutoffs", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    train = commands.add_parser("fit")
    train.add_argument("--input", type=Path, required=True)
    train.add_argument("--model", type=Path, required=True)
    pred = commands.add_parser("predict")
    pred.add_argument("--input", type=Path, required=True)
    pred.add_argument("--model", type=Path, required=True)
    pred.add_argument("--output", type=Path, required=True)
    pred.add_argument(
        "--until-exclusive",
        metavar="YYYY-MM-DD",
        help="exclusive local date (default 2013-12-24)",
    )
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.panel, args.cutoffs, args.output)
    elif args.command == "fit":
        fit(args.input, args.model)
    else:
        predict(args.input, args.model, args.output, args.until_exclusive)


if __name__ == "__main__":
    main()
