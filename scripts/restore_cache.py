"""Rebuild and verify the four omitted, deterministic training inputs from the signed panels."""

from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory

RESEARCH = Path(__file__).resolve().parents[1] / "research"
sys.path.insert(0, str(RESEARCH))
from stage2 import study


def main():
    output = study.OUT
    manifest = json.loads((output / "freeze.json").read_text())["sha256"]
    destination = output / "cache"
    destination.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=destination) as scratch:
        study.OUT = Path(scratch)
        try:
            study.prepare(False)
        finally:
            study.OUT = output
        pairs = [
            (
                Path(scratch) / "cache" / f"{fold}_fit.npz",
                destination / f"{fold}_fit.npz",
            )
            for fold in study.FOLDS
        ]
        for rebuilt, target in pairs:
            key = str(target.relative_to(RESEARCH))
            if study.sha(rebuilt) != manifest[key]:
                raise ValueError(f"Rebuilt cache differs from the original: {key}")
        for rebuilt, target in pairs:
            rebuilt.replace(target)
    print("All four fold training inputs match the original SHA-256 digests.")


if __name__ == "__main__":
    main()
