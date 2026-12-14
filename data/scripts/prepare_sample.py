#!/usr/bin/env python3
"""Recover the frozen sample's raw SQLite placements and the V3 metadata input."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys
from contextlib import closing

ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS = ROOT / "repository_classifier/results/classifier_predictions.csv"
FROZEN = ROOT / "RQ1_Extension/data/sample_placements.csv"
FIELDS = ["file_sha", "repo_full_name", "files_in_repository", "full_dataset_distinct_repositories"]

sys.path.insert(0, str(ROOT / "repository_classifier/scripts"))
from classify import rule_classify


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reconstruct_sample(db, metadata, design):
    candidates = {
        name for name, row in metadata.items()
        if row["description"].strip() and row["language"].strip()
    }
    source = db.resolve().as_uri() + "?mode=ro&immutable=1"
    # The original table is wide. A sequential scan avoids random lookups
    # through the repository index and selects only IDs with fetched content.
    with closing(sqlite3.connect(source, uri=True)) as conn:
        fetched = {
            name for (name,) in conn.execute(
                "SELECT repo_full_name FROM artifacts NOT INDEXED WHERE content_fetched = 1"
            )
            if name in candidates
        }
    if len(fetched) != design["eligible_repositories_reported"]:
        raise ValueError(f"Reconstructed eligible frame has {len(fetched):,} distinct repositories")
    ordered = random.Random(design["sampling_seed"]).sample(sorted(fetched), design["sample_size"])
    checksum = hashlib.sha256(("\n".join(ordered) + "\n").encode("utf-8")).hexdigest()
    if checksum != design["ordered_sample_sha256"]:
        raise ValueError("Ordered sample IDs differ from the upstream sample")
    return ordered, len(fetched), checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Original v1.0.0 SQLite release")
    parser.add_argument("--rq1-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    full = args.rq1_results
    design = json.loads((ROOT / "repository_classifier/data/study_design.json").read_text())
    predictions = {row["repo_full_name"]: row for row in read_csv(PREDICTIONS)}
    raw_metadata = {row["repo_full_name"]: row
                    for row in read_csv(full / "repository_classification_inputs.csv")}
    sample_ids, frame_size, sample_checksum = reconstruct_sample(args.db, raw_metadata, design)
    names = set(sample_ids)
    if names != set(predictions):
        raise ValueError("Sample does not match the frozen prediction IDs")
    metadata = [raw_metadata[name] for name in sample_ids]

    for row in metadata:
        saved = predictions[row["repo_full_name"]]
        # Replay the seed stage with exactly the fields given to fresh inference.
        evidence = {key: row[key] for key in ("repo_full_name", "description", "language")}
        rules = rule_classify(evidence)
        if (rules["predicted_category"] != saved["rule_category"] or
            rules["heuristic_score"] != float(saved["rule_score"]) or
            rules["heuristic_margin"] != float(saved["rule_margin"])):
            raise ValueError(f"Rule-stage evidence does not match for {row['repo_full_name']}")

    with gzip.open(full / "content_repository_placements.csv.gz", "rt", encoding="utf-8", newline="") as source:
        placements = [row for row in csv.DictReader(source) if row["repo_full_name"] in names]
    hashes = {row["file_sha"] for row in placements}
    frequencies = {row["file_sha"]: row["distinct_repositories"] for row in read_csv(full / "reuse_by_content.csv")
                   if row["file_sha"] in hashes}
    for row in placements:
        row["full_dataset_distinct_repositories"] = frequencies[row["file_sha"]]
    observed = sorted(tuple(row[key] for key in FIELDS) for row in placements)
    expected = sorted(tuple(row[key] for key in FIELDS) for row in read_csv(FROZEN))
    if observed != expected:
        raise ValueError("The raw placements or global hash frequencies differ from the frozen sample")

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "sample_placements.csv", FIELDS, placements)
    write_csv(args.output / "sample_metadata.csv", ["repo_full_name", "description", "language"],
              metadata)
    audit = {
        "eligible_repositories": frame_size,
        "sampling_seed": design["sampling_seed"],
        "ordered_sample_sha256": sample_checksum,
        "repositories": len(names),
        "frozen_placements_matched": len(placements),
        "metadata_fields_replayed": ["repo_full_name", "description", "language"],
        "rule_categories_scores_and_margins_matched": len(metadata),
    }
    (args.output / "sample_preparation_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Matched {len(names):,} repositories, rule-stage records, and all "
          f"{len(placements):,} frozen placements")


if __name__ == "__main__":
    main()
