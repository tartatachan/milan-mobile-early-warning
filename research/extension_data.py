"""Verify the Dec 3–23 extension or the Dec 24–31 holdout with the original reducer."""

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import prepare_data

ORIGINAL = Path(__file__).resolve().parent / "data"
EXTENSION = ORIGINAL / "extension"
EXTENSION_DAYS = [dt.date(2013, 12, i) for i in range(3, 24)]
FINAL_DAYS = [dt.date(2013, 12, i) for i in range(24, 32)]


def preceding_boundary(previous_dir):
    old_panel = previous_dir / "activity.csv.gz"
    if old_panel.is_file():
        with gzip.open(old_panel, "rt", newline="") as file:
            header = next(file).strip()
            for row in file:
                last_utc = row.split(",", 1)[0]
        return header, last_utc

    # A fresh checkout can reuse the extension's published, audited boundary.
    receipt = json.loads((previous_dir / "check.json").read_text())
    manifest = json.loads((previous_dir / "manifest.json").read_text())
    if receipt["panel_sha256"] != manifest["panel_sha256"]:
        raise ValueError("Preceding interval receipt does not match its manifest")
    with (previous_dir / "cells.csv").open(newline="") as file:
        cells = [row["cell_id"] for row in csv.DictReader(file)]
    if len(cells) != manifest["cells"]:
        raise ValueError("Preceding interval has incomplete grid metadata")
    return ",".join(["timestamp_utc", *cells]), receipt["last_utc"]


def check_panel(output_dir, previous_dir, days):
    """Verify the assembled extension and the ten-minute join to the preceding panel."""
    manifest = json.loads((output_dir / "manifest.json").read_text())
    path = output_dir / "activity.csv.gz"
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != manifest["panel_sha256"]:
            raise ValueError("Panel fingerprint does not match its manifest")
    header, last_original = preceding_boundary(previous_dir)
    last = dt.datetime.fromisoformat(last_original)
    observed = ticks = 0
    with gzip.open(path, "rt", newline="") as file:
        if next(file).strip() != header:
            raise ValueError("Grid IDs or order differ between the two panels")
        for timestamp, *values in csv.reader(file):
            current = dt.datetime.fromisoformat(timestamp)
            if current - last != dt.timedelta(minutes=10):
                raise ValueError(f"Missing or overlapping timestamp near {timestamp}")
            if len(values) != len(prepare_data.CELLS):
                raise ValueError(f"Missing grid column at {timestamp}")
            for text in values:
                if text:
                    if not math.isfinite(float(text)) or float(text) < 0:
                        raise ValueError(f"Invalid activity at {timestamp}")
                    observed += 1
            last = current
            ticks += 1
    if ticks != len(days) * 144 or observed != manifest["finite_entries"]:
        raise ValueError("Panel totals disagree with daily summaries")
    if [x["local_date"] for x in manifest["files"]] != [str(day) for day in days]:
        raise ValueError("The daily source files do not cover the extension interval")
    info = dict(
        timestamps=ticks,
        cells=len(prepare_data.CELLS),
        observed=observed,
        missing=ticks * len(prepare_data.CELLS) - observed,
        join_minutes=10,
        previous_utc=last_original,
        last_utc=last.isoformat(),
        raw_bytes=sum(r["bytes"] for r in manifest["files"]),
        panel_sha256=manifest["panel_sha256"],
    )
    (output_dir / "check.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-cache", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--final-week",
        action="store_true",
        help="use Dec 24–31 and check the join to the Dec 3–23 extension",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    metadata = json.loads((ORIGINAL / "source_metadata.json").read_text())
    records = {r["filename"]: r for r in metadata["files"]}
    output_dir = ORIGINAL / "final_week" if args.final_week else EXTENSION
    previous_dir = EXTENSION if args.final_week else ORIGINAL
    days = FINAL_DAYS if args.final_week else EXTENSION_DAYS
    # The imported reducer runs in this separate process with a distinct output directory.
    prepare_data.DATA = output_dir
    prepare_data.DATES = days

    def one(day):
        filename = f"sms-call-internet-mi-{day}.txt"
        return prepare_data.raw_day(records[filename], day, args.raw_cache)

    # Start any already cached originals immediately while other files download.
    order = sorted(
        days,
        key=lambda d: not (
            args.raw_cache
            and (args.raw_cache / f"sms-call-internet-mi-{d}.txt").is_file()
        ),
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        receipts = list(pool.map(one, order))
    prepare_data.assemble(metadata, sorted(receipts, key=lambda r: r["local_date"]))
    check_panel(output_dir, previous_dir, days)


if __name__ == "__main__":
    main()
