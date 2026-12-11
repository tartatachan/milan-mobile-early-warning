"""One frozen causal TCN family for Milan spatial and target ablations."""

import argparse
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


TZ = ZoneInfo("Europe/Rome")
SEED = 20261210
LOOKBACK, HORIZON, WIDTH, BATCH, EPOCHS = 36, 6, 12, 512, 5
WARMUP_START, SUPERVISED_START = "2013-11-01", "2013-11-17"
COMMON = (
    "local_level",
    "local_lag144",
    "local_lag1008",
    "local_train_mean_log",
    "local_clock_sin",
    "local_clock_cos",
    "local_weekday",
    "residual_slot_mean7d",
    "residual_slot_sd7d",
    "residual_delta",
    "residual_z",
    "macro_level",
    "macro_delta",
    "macro_level_lag1",
    "macro_sd6_lag1",
    "macro_coverage_lag1",
)
SPATIAL = ("level_lag1", "sd6_lag1", "spread_lag1", "gradient_lag1", "coverage_lag1")
ARMS, OBJECTIVES = ("control", "near", "far"), ("early", "hazard", "aux")


def midnight(value):
    return int(datetime.combine(date.fromisoformat(value), time.min, TZ).timestamp())


def read_panel(path, arm, end, with_activity):
    """Return only the prefix ending before the requested local date; inference ignores labels."""
    stop = midnight(end)
    with np.load(path, allow_pickle=False) as raw:
        ts = raw["utc_seconds"]
        n = np.searchsorted(ts, stop)
        if (
            not n
            or ts[0] != midnight(WARMUP_START)
            or ts[n - 1] + 600 != stop
            or np.any(np.diff(ts[:n]) != 600)
        ):
            raise ValueError("missing ten-minute bins or requested end outside panel")
        times, cells, cut = ts[:n], raw["cells"], raw["cutoffs"].astype(float)
        if (
            len(set(cells)) != len(cells)
            or cut.shape != cells.shape
            or not np.isfinite(cut).all()
        ):
            raise ValueError("invalid target cells or cutoffs")
        names = list(raw["feature_names"].astype(str))
        wanted = list(COMMON) + (
            [] if arm == "control" else [f"{arm}_{name}" for name in SPATIAL]
        )
        if len(set(names)) != len(names):
            raise ValueError("duplicate feature names")
        view = raw["X"][:n]
        if view.shape != (n, len(cells), len(names)):
            raise ValueError("misaligned feature axes")
        x = np.zeros((n, len(cells), len(COMMON) + len(SPATIAL)), dtype=np.float32)
        x[:, :, : len(wanted)] = view[:, :, [names.index(name) for name in wanted]]
        if arm == "control":
            x[:, :, len(COMMON) :] = np.nan
        a = raw["activity"][:n].astype(float) if with_activity else None
        if a is not None and (
            a.shape != (n, len(cells)) or (a < 0).any() or np.isinf(a).any()
        ):
            raise ValueError("invalid activity values")
    if np.isinf(x).any():
        raise ValueError("features contain infinity")
    return x, times, cells, cut, a


def scaler(x):
    """Pooled feature scales across warm-up grid-bins, with an explicit all-missing fallback."""
    mean, scale = [], []
    for channel in np.moveaxis(x, -1, 0):
        valid = channel[np.isfinite(channel)].astype(float)
        mean.append(float(valid.mean()) if len(valid) else 0.0)
        sd = float(valid.std()) if len(valid) else 0.0
        scale.append(sd if sd > 1e-6 else 1.0)
    return mean, scale


def windows(x, mean, scale):
    seen = np.isfinite(x)
    z = np.where(
        seen,
        (x - np.array(mean, dtype=np.float32)) / np.array(scale, dtype=np.float32),
        0.0,
    )
    tokens = np.concatenate([z, seen], axis=2).astype(np.float32, copy=False)
    tokens = np.pad(tokens, [(LOOKBACK - 1, 0), (0, 0), (0, 0)])
    return np.lib.stride_tricks.sliding_window_view(tokens, LOOKBACK, axis=0)


def targets(activity, cutoff):
    """Use 0 for no high, 1..6 for its first lag and -1 for censored or current high."""
    lags = np.full(activity.shape, -1, dtype=np.int8)
    future = np.lib.stride_tricks.sliding_window_view(activity[1:], HORIZON, axis=0)
    valid = (
        np.isfinite(future).all(axis=2)
        & np.isfinite(activity[:-HORIZON])
        & (activity[:-HORIZON] <= cutoff)
    )
    crossings = future > cutoff[None, :, None]
    first = np.where(crossings.any(axis=2), crossings.argmax(axis=2) + 1, 0)
    lags[:-HORIZON] = np.where(valid, first, -1)
    return lags


def aux_scaler(warm_activity):
    sd = np.nanstd(np.log1p(warm_activity), axis=0)
    if not np.isfinite(sd).all():
        raise ValueError("each target needs warm-up activity for auxiliary scaling")
    return np.where(sd > 1e-6, sd, 1.0)


def amplitude_target(activity, row, col, cut, scale):
    observed = activity[row[:, None] + np.arange(3, 7), col[:, None]]
    return ((np.log1p(observed) - np.log1p(cut[col, None])) / scale[col, None]).astype(
        np.float32
    )


class CausalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.left = 2 * dilation
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=dilation)

    def forward(self, x):
        return F.relu(x + self.conv(F.pad(x, (self.left, 0))))


class Network(nn.Module):
    def __init__(self, objective):
        super().__init__()
        channels = 2 * (len(COMMON) + len(SPATIAL))
        self.stem = nn.Conv1d(channels, WIDTH, 1)
        self.blocks = nn.Sequential(*(CausalBlock(d) for d in (1, 2, 4, 8, 16)))
        self.readout = nn.Sequential(
            nn.Linear(WIDTH, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, {"early": 1, "hazard": 6, "aux": 5}[objective]),
        )

    def forward(self, x):
        encoded = self.blocks(F.relu(self.stem(x)))
        return self.readout(encoded[:, :, -1])


def loss_value(logits, first, objective, amplitude=None):
    if objective == "hazard":
        steps = torch.arange(1, HORIZON + 1, device=logits.device)
        actual = first[:, None]
        at_risk = (actual == 0) | (actual >= steps)
        event = (actual == steps).to(logits.dtype)
        bits = F.binary_cross_entropy_with_logits(logits, event, reduction="none")
        return (at_risk * bits).sum(dim=1).mean()
    loss = F.binary_cross_entropy_with_logits(
        logits[:, 0], (first >= 3).to(logits.dtype)
    )
    if objective == "aux":
        loss = loss + 0.25 * F.huber_loss(logits[:, 1:], amplitude, delta=1.0)
    return loss


def probabilities(logits, objective):
    if objective == "hazard":
        survive = torch.cumprod(torch.sigmoid(-logits), dim=1)
        return survive[:, 1] - survive[:, 5]
    return torch.sigmoid(logits[:, 0])


def configure():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


def fit(args):
    if args.fit_start != SUPERVISED_START or args.fit_end <= args.fit_start:
        raise ValueError("supervised training starts after 1–16 November warm-up")
    configure()
    x, ts, cells, cut, activity = read_panel(args.input, args.arm, args.fit_end, True)
    start = np.searchsorted(ts, midnight(args.fit_start))
    mean, scale = scaler(x[:start])
    history = windows(x, mean, scale)
    lag = targets(activity[start:], cut)
    rel, col = np.where(lag >= 0)
    row = rel + start
    first = torch.from_numpy(lag[rel, col].astype(np.int64))
    if not ((first >= 3).any() and (first < 3).any()):
        raise ValueError("training requires both early and non-early outcomes")
    aux_sd = aux_scaler(activity[:start])
    amplitude = None
    if args.objective == "aux":
        amplitude = torch.from_numpy(amplitude_target(activity, row, col, cut, aux_sd))
    model = Network(args.objective)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    losses = []
    for epoch in range(EPOCHS):
        total = 0.0
        for batch in torch.randperm(len(row)).split(BATCH):
            keys = batch.numpy()
            actual_x = torch.from_numpy(
                np.ascontiguousarray(history[row[keys], col[keys]])
            )
            optimizer.zero_grad(set_to_none=True)
            loss = loss_value(
                model(actual_x),
                first[batch],
                args.objective,
                amplitude[batch] if amplitude is not None else None,
            )
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(keys)
        losses.append(total / len(row))
        print(
            f"{args.arm} {args.objective} {epoch + 1}/{EPOCHS} train_loss={losses[-1]:.7f}",
            flush=True,
        )
    if not np.isfinite(losses).all():
        raise ValueError("nonfinite training loss")
    checkpoint = dict(
        weights=model.state_dict(),
        arm=args.arm,
        objective=args.objective,
        cells=cells.tolist(),
        cutoffs=cut.tolist(),
        mean=mean,
        scale=scale,
        warmup_start=WARMUP_START,
        warmup_end=args.fit_start,
        fit_start=args.fit_start,
        fit_end=args.fit_end,
        train_n=len(row),
        train_early_n=int((first >= 3).sum()),
        train_loss=losses,
        common_channels=list(COMMON),
        spatial_slots=list(SPATIAL),
        amplitude_scale=aux_sd.tolist(),
        seed=SEED,
        epochs=EPOCHS,
        torch_version=str(torch.__version__),
    )
    args.model.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.model.with_suffix(".part")
    torch.save(checkpoint, temporary)
    temporary.replace(args.model)


@torch.inference_mode()
def predict(args):
    configure()
    chk = torch.load(args.model, map_location="cpu", weights_only=True)
    if args.start < chk["fit_end"] or args.end <= args.start:
        raise ValueError("inference must cover a nonempty post-training interval")
    x, ts, cells, cut, _ = read_panel(args.input, chk["arm"], args.end, False)
    if not np.array_equal(cells, chk["cells"]) or not np.array_equal(
        cut, chk["cutoffs"]
    ):
        raise ValueError("inference target cells/cutoffs differ from the fit")
    if list(COMMON) != chk["common_channels"] or list(SPATIAL) != chk["spatial_slots"]:
        raise ValueError("inference feature slots differ from the fit")
    history = windows(x, chk["mean"], chk["scale"])
    model = Network(chk["objective"]).eval()
    model.load_state_dict(chk["weights"])
    first = np.searchsorted(ts, midnight(args.start))
    count = (len(ts) - first) * len(cells)
    output = np.empty(count, dtype=np.float32)
    for low in range(0, count, BATCH):
        idx = np.arange(low, min(low + BATCH, count))
        t, c = first + idx // len(cells), idx % len(cells)
        values = torch.from_numpy(np.ascontiguousarray(history[t, c]))
        output[idx] = probabilities(model(values), chk["objective"]).numpy()
    if not np.isfinite(output).all() or ((output < 0) | (output > 1)).any():
        raise ValueError("invalid predicted probability")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".part.npz")
    np.savez_compressed(
        tmp, scores=output.reshape(-1, len(cells)), utc_seconds=ts[first:], cells=cells
    )
    tmp.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    fitter = tasks.add_parser("fit")
    pred = tasks.add_parser("predict")
    for command in (fitter, pred):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--model", type=Path, required=True)
    fitter.add_argument("--arm", choices=ARMS, required=True)
    fitter.add_argument("--objective", choices=OBJECTIVES, required=True)
    fitter.add_argument("--fit-start", default=SUPERVISED_START)
    fitter.add_argument("--fit-end", required=True)
    pred.add_argument("--start", required=True)
    pred.add_argument("--end", required=True)
    pred.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    (fit if args.task == "fit" else predict)(args)


if __name__ == "__main__":
    main()
