#!/usr/bin/env python3
"""Regenerate concentration tables from the saved histogram or compare a raw run."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

from full_rq1 import histogram_metrics, write_reuse_tables

REFERENCE = Path(__file__).resolve().parents[1] / "results/full"
TABLES = ["reuse_distribution.csv", "reuse_ccdf.csv", "concentration.csv"]


def compare(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError("Metric keys differ")
    for key, value in expected.items():
        if not math.isclose(value, actual[key], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{key}: expected {value}, found {actual[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--saved-output", type=Path)
    mode.add_argument("--raw-results", type=Path)
    args = parser.parse_args()
    expected = json.loads((REFERENCE / "summary.json").read_text())
    if args.raw_results:
        output = args.raw_results
        actual = json.loads((output / "summary.json").read_text())
        compare(actual["metrics"], expected["metrics"])
        compare(actual["input"]["table_counts"], expected["input"]["table_counts"])
        audit = json.loads((REFERENCE.parent / "verification/historical_full_output_audit.json").read_text())
        for name, record in audit["outputs"].items():
            if not name.endswith(".csv") and not name.endswith(".csv.gz"):
                continue
            path = output / name
            source = gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")
            with source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != record["sha256"]:
                raise ValueError(f"Raw output checksum mismatch: {name}")
    else:
        output = args.saved_output
        output.mkdir(parents=True, exist_ok=True)
        with (REFERENCE / TABLES[0]).open(newline="") as source:
            hist = Counter({int(row["distinct_repositories"]): int(row["unique_contents"])
                            for row in csv.DictReader(source)})
        actual = histogram_metrics(hist, expected["metrics"]["file_occurrences"])
        compare(actual, expected["metrics"])
        write_reuse_tables(output, hist, actual)
        summary = {
            "source": "Saved reuse histogram and recorded occurrence/table counts",
            "metrics": actual,
            "input": {"table_counts": expected["input"]["table_counts"]},
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name in TABLES:
        if (output / name).read_bytes() != (REFERENCE / name).read_bytes():
            raise ValueError(f"Reference table mismatch: {name}")
    print(f"Full RQ1 metrics and reference tables verified in {output}")


if __name__ == "__main__":
    main()
