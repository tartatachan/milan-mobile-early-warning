"""Prepare the Milan Internet panel from daily files verified against Harvard Dataverse.

Use Python 3.11+ and curl. Each original day is about 300–400 MB. A cached
aggregate contains only the preselected squares and the Internet column.
"""

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

DATA = Path(__file__).resolve().parent / "data"
DATAVERSE_FILES = "https://dataverse.harvard.edu/api/access/datafile/"
ROME = ZoneInfo("Europe/Rome")
DATES = [dt.date(2013, 11, 1) + dt.timedelta(days=i) for i in range(32)]
CENTRES = (25, 50, 75)
CELLS = sorted(
    100 * row + col + 1
    for r in CENTRES
    for c in CENTRES
    for row in range(r - 2, r + 3)
    for col in range(c - 2, c + 3)
)
BYTES_TO_COLUMN = {str(cell).encode(): i for i, cell in enumerate(CELLS)}


def date_ticks(day):
    midnight = dt.datetime.combine(day, dt.time(), tzinfo=ROME)
    return int(midnight.timestamp()) * 1000


def download(meta, path):
    """Resume partial transfers. File size and contents are checked by the caller."""
    for attempt in range(4):
        if path.is_file() and path.stat().st_size == meta["filesize"]:
            return
        result = subprocess.run(
            [
                "curl",
                "-fLsS",
                "--continue-at",
                "-",
                "--connect-timeout",
                "20",
                "--max-time",
                "1200",
                DATAVERSE_FILES + str(meta["id"]),
                "-o",
                str(path),
            ]
        )
        if result.returncode == 0:
            return
        if attempt < 3:
            time.sleep(2**attempt)
    raise RuntimeError(f"Could not download {meta['filename']}")


def reduce_day(path, day):
    start = date_ticks(day)
    bins = (date_ticks(day + dt.timedelta(days=1)) - start) // 600000
    amounts = [[None] * len(CELLS) for _ in range(bins)]
    with path.open("rb") as raw:
        for line in raw:
            square, _, rest = line.partition(b"\t")
            column = BYTES_TO_COLUMN.get(square)
            if column is None:
                continue
            fields = rest.rstrip(b"\r\n").split(b"\t")
            if len(fields) != 7:
                raise ValueError("Expected eight CDR columns")
            offset = int(fields[0]) - start
            tick, remainder = divmod(offset, 600000)
            if remainder or not 0 <= tick < bins:
                raise ValueError("Timestamp outside the local day or off bin edges")
            if not fields[-1]:
                continue
            activity = float(fields[-1])
            if not math.isfinite(activity) or activity < 0:
                raise ValueError("Invalid Internet activity")
            row = amounts[tick]
            row[column] = activity + (row[column] or 0.0)

    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    for i, row in enumerate(amounts):
        timestamp = dt.datetime.fromtimestamp(
            (start + i * 600000) / 1000, tz=dt.timezone.utc
        )
        writer.writerow([timestamp.isoformat(), *row])
    encoded = gzip.compress(buf.getvalue().encode(), compresslevel=5, mtime=0)
    finite = sum(value is not None for row in amounts for value in row)
    return encoded, bins, finite


def raw_day(meta, day, cache):
    output = DATA / "daily" / f"{day.isoformat()}.csv.gz"
    receipt = output.with_suffix(".json")
    if receipt.exists() and output.is_file():
        saved = json.loads(receipt.read_text())
        shard_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
        if (
            saved["raw_md5"] == meta["md5"]
            and saved["cells"] == CELLS
            and shard_sha256 == saved["output_sha256"]
        ):
            return saved

    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="milan-day-") as tmp:
        path = cache / meta["filename"] if cache else None
        if path is None or not path.is_file():
            if cache:
                cache.mkdir(parents=True, exist_ok=True)
                path = cache / (meta["filename"] + ".part")
            else:
                path = Path(tmp) / "raw.txt"
            download(meta, path)
        size = path.stat().st_size
        with path.open("rb") as file:
            md5 = hashlib.file_digest(file, "md5").hexdigest()
        if size != meta["filesize"] or md5 != meta["md5"]:
            raise ValueError(f"Original size/MD5 mismatch for {day}: {size} {md5}")

        encoded, bins, finite = reduce_day(path, day)
        saved = dict(
            local_date=str(day),
            source_id=meta["id"],
            filename=meta["filename"],
            url=DATAVERSE_FILES + str(meta["id"]),
            bytes=size,
            raw_md5=md5,
            output_sha256=hashlib.sha256(encoded).hexdigest(),
            cells=CELLS,
            timestamps=bins,
            finite_entries=finite,
        )
        # An interrupted write never replaces the preceding valid shard or receipt.
        for target, contents in (
            (output, encoded),
            (receipt, (json.dumps(saved, indent=2) + "\n").encode()),
        ):
            with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as file:
                file.write(contents)
            os.replace(file.name, target)
        if cache and path.name.endswith(".part"):
            path.unlink(missing_ok=True)
        print("Verified and aggregated:", day, flush=True)
        return saved


def assemble(meta, receipts):
    output = DATA / "activity.csv.gz"
    with tempfile.NamedTemporaryFile(dir=DATA, delete=False) as raw:
        with gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6
        ) as out:
            out.write(("timestamp_utc," + ",".join(map(str, CELLS)) + "\r\n").encode())
            for day in DATES:
                out.write(
                    gzip.decompress((DATA / "daily" / f"{day}.csv.gz").read_bytes())
                )
    os.replace(raw.name, output)

    with (DATA / "cells.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cell_id", "row", "col"])
        writer.writerows((cell, *divmod(cell - 1, 100)) for cell in CELLS)

    manifest = dict(
        source=meta["source"],
        version=meta["version"],
        download_endpoint=DATAVERSE_FILES,
        interval_minutes=10,
        aggregation=(
            "Sum nonmissing Internet activity (column 8) across country codes for each "
            "square and timestamp. All-null or absent cell-time stays missing; "
            "genuine numeric zeros retained."
        ),
        spatial_sampling=(
            "225 grid squares in nine 5x5 blocks, centered at row/column 25,50,75 "
            "on zero-based 100x100 grid; square ID = 100*row + col + 1."
        ),
        first_local_date=str(DATES[0]),
        last_local_date=str(DATES[-1]),
        timestamps=sum(r["timestamps"] for r in receipts),
        cells=len(CELLS),
        finite_entries=sum(r["finite_entries"] for r in receipts),
        panel_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        files=[
            {k: v for k, v in receipt.items() if k != "cells"} for receipt in receipts
        ],
    )
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--raw-cache", type=Path)
    parser.add_argument(
        "--days-only",
        type=dt.date.fromisoformat,
        nargs="+",
        help="cache the named original dates without assembling a panel",
    )
    args = parser.parse_args()
    meta = json.loads((DATA / "source_metadata.json").read_text())
    by_file = {d["filename"]: d for d in meta["files"]}
    days = sorted(set(args.days_only)) if args.days_only else DATES
    if set(days) - set(DATES):
        parser.error("date outside the fixed pilot period")

    def one(day):
        return raw_day(by_file[f"sms-call-internet-mi-{day}.txt"], day, args.raw_cache)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        receipts = list(pool.map(one, days))
    if not args.days_only:
        assemble(meta, receipts)


if __name__ == "__main__":
    main()
