"""Read the three signed Milan Internet activity panels on their original UTC bin clock."""

import csv
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def read_panel(research_dir):
    """Return UTC bin starts in seconds, ascending numeric square IDs, and raw telemetry."""
    data_dir = Path(research_dir) / "data"
    expected_ids = None
    periods, clocks = [], []
    for directory in (data_dir, data_dir / "extension", data_dir / "final_week"):
        source = directory / "activity.csv.gz"
        expected_hash = json.loads((directory / "manifest.json").read_text())["panel_sha256"]
        with source.open("rb") as raw:
            if hashlib.file_digest(raw, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"Activity snapshot differs from manifest: {source}")
        with gzip.open(source, "rt", newline="") as file:
            rows = csv.reader(file)
            ids = np.array(next(rows)[1:], dtype=int)
            order = np.argsort(ids)
            if len(ids) != 225 or len(np.unique(ids)) != 225:
                raise ValueError("The study requires 225 unique sampled squares")
            if expected_ids is None:
                expected_ids = ids[order]
            if not np.array_equal(expected_ids, ids[order]):
                raise ValueError("Inconsistent grid identifiers between snapshots")
            times, values = [], []
            for row in rows:
                stamp = datetime.fromisoformat(row[0])
                if stamp.tzinfo is None:
                    raise ValueError("Timezone missing from input")
                times.append(int(stamp.timestamp()))
                values.append([float(v) if v else np.nan for v in row[1:]])
            array = np.asarray(values, dtype=np.float64)
            if array.shape != (len(times), len(ids)) or np.isinf(array).any() or (array < 0).any():
                raise ValueError("Invalid activity measurements")
            periods.append(array[:, order])
            clocks.append(np.array(times, dtype=np.int64))
    clock = np.concatenate(clocks)
    if not np.all(np.diff(clock) == 600):
        raise ValueError("Expected consecutive ten-minute bins across all snapshots")
    return clock, expected_ids, np.concatenate(periods)
