"""Inspect the forecast scores and alert decisions preceding a Milan activity peak."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
MILAN = ZoneInfo("Europe/Rome")
EXAMPLES = [(2551, "2013-12-24T20:20"), (5224, "2013-12-25T18:20")]
POLICIES = ("fixed", "quantile", "feedback")
REASONS = {
    "early_hit": "warned at least 20 minutes early",
    "no_legal_early_window": "no evaluable early window",
    "below_threshold": "every early score was below the cutoff",
    "cooldown": "the cell was in cooldown at every qualifying origin",
    "quota": "no daily slot was available at qualifying origins",
    "mixed": "qualifying origins encountered cooldown and quota",
}


def milan_time(value):
    time = datetime.fromisoformat(value)
    return time.replace(tzinfo=MILAN) if time.tzinfo is None else time.astimezone(MILAN)


def print_event(row):
    print(f"\nCell {row['cell']}  |  Peak {row['onset_at']}  |  Evaluable early windows {row['legal_early_windows']}")
    for policy in POLICIES:
        lead = row[f"{policy}_hit_lead_minutes"]
        outcome = f"lead {float(lead):g} min" if lead else "no matched alert"
        reason = REASONS[row[f"{policy}_reason"]]
        print(f"  {policy:<9} {outcome:<19} {reason}")

    if row["early_origin_bins"]:
        columns = ["early_origin_bins", "early_scores", *(f"{policy}_thresholds" for policy in POLICIES)]
        values = [row[col].split("|") for col in columns]
        if len({len(sequence) for sequence in values}) != 1:
            raise ValueError("Stored decision windows have inconsistent lengths")
        windows = zip(*values)
        print("  Origin bin start                Score     Fixed  Quantile  Feedback")
        for start, score, fixed, quantile, feedback in windows:
            print(f"  {start:27} {float(score):.4f}    {float(fixed):.4f}   {float(quantile):.4f}    {float(feedback):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", type=int, help="Milan cell ID, used together with --onset")
    parser.add_argument("--onset", help="Peak start in Milan local time, e.g. 2013-12-25T18:20")
    args = parser.parse_args()
    if (args.cell is None) != (args.onset is None):
        parser.error("Supply both --cell and --onset")
    wanted = EXAMPLES if args.cell is None else [(args.cell, args.onset)]
    try:
        events = {(cell, milan_time(time)) for cell, time in wanted}
    except ValueError:
        parser.error("Use an ISO date and time for --onset")

    with (ROOT / "research/stage3/results/event_turnover.csv").open(newline="", encoding="utf8") as handle:
        matches = [row for row in csv.DictReader(handle) if (int(row["cell"]), milan_time(row["onset_at"])) in events]
    if len(matches) != len(events):
        parser.error("Requested peak absent from the recorded events")
    print("Peak warnings and decision thresholds (Europe/Rome)")
    for row in matches:
        print_event(row)


if __name__ == "__main__":
    main()
