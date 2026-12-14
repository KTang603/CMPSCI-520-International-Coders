#!/usr/bin/env python3
"""Measure exact-content reuse by predicted repository category."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "RQ1/scripts"))
sys.path.insert(0, str(ROOT / "repository_classifier/scripts"))

from evaluate_classifier import ANNOTATIONS, CATEGORIES, PREDICTIONS, confusion, read_labels
from full_rq1 import histogram_metrics, write_reuse_tables

COMPONENT = ROOT / "RQ1_Extension"
PLACEMENTS = COMPONENT / "data/sample_placements.csv"
REFERENCE = COMPONENT / "results/reference"
SENSITIVITY_REFERENCE = COMPONENT / "results/sensitivity"
DESIGN = ROOT / "repository_classifier/data/study_design.json"


def wilson(count, total, z=norm.ppf(.975)):
    share = count / total
    divisor = 1 + z * z / total
    center = (share + z * z / (2 * total)) / divisor
    half = z * np.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / divisor
    return max(0, center - half), min(1, center + half)


def jackknife_se(values):
    n = len(values)
    if n > 1 and np.isfinite(values).all():
        return np.sqrt((n - 1) / n * np.sum((values - values.mean()) ** 2))
    return np.nan


def metrics(placements, labels):
    n = len(labels)
    category_index = {category: i for i, category in enumerate(CATEGORIES)}
    all_index = len(CATEGORIES)
    hashes_by_repo = defaultdict(set)
    repos_by_hash = defaultdict(set)
    files_by_repo = Counter()
    for sha, repo, files in placements[["file_sha", "repo_full_name", "files_in_repository"]].itertuples(index=False, name=None):
        hashes_by_repo[repo].add(sha)
        repos_by_hash[sha].add(repo)
        files_by_repo[repo] += files
    if set(hashes_by_repo) != set(labels):
        raise ValueError("Placement and prediction repository IDs differ")

    unique = np.zeros(all_index + 1, dtype=int)
    shared = np.zeros_like(unique)
    within = np.zeros_like(unique)
    for repos in repos_by_hash.values():
        groups = Counter(category_index[labels[repo]] for repo in repos)
        for index in groups.keys() | {all_index}:
            unique[index] += 1
            shared[index] += len(repos) >= 2
        for index, count in groups.items():
            within[index] += count >= 2

    # Every deletion can change a category's reuse rate, including categories
    # other than the deleted repository's category.
    replicates = np.full((n, len(unique)), np.nan)
    for i, (repo, category) in enumerate(labels.items()):
        remaining_unique = unique.copy()
        remaining_shared = shared.copy()
        index = category_index[category]
        for sha in hashes_by_repo[repo]:
            others = repos_by_hash[sha] - {repo}
            other_categories = {category_index[labels[other]] for other in others}
            if index not in other_categories:
                remaining_unique[index] -= 1
                remaining_shared[index] -= bool(others)
            if not others:
                remaining_unique[all_index] -= 1
            elif len(others) == 1:
                remaining_shared[all_index] -= 1
                remaining_shared[next(iter(other_categories))] -= 1
        np.divide(remaining_shared, remaining_unique, out=replicates[i], where=remaining_unique > 0)

    critical = t.ppf(.975, n - 1)
    rows = []
    for index, category in enumerate(CATEGORIES + ["ALL"]):
        repos = [repo for repo in labels if category == "ALL" or labels[repo] == category]
        rate = shared[index] / unique[index] if unique[index] else np.nan
        se = jackknife_se(replicates[:, index])
        low = high = np.nan
        if np.isfinite(se) and se > 1e-15:
            low, high = max(0, rate - critical * se), min(1, rate + critical * se)
        share_low, share_high = (1., 1.) if category == "ALL" else wilson(len(repos), n)
        rows.append({
            "category": category, "repositories": len(repos),
            "files": sum(files_by_repo[repo] for repo in repos),
            "unique_hashes": unique[index], "shared_hashes": shared[index],
            "reuse_rate": rate, "jackknife_se": se, "reuse_ci_low": low, "reuse_ci_high": high,
            "within_category_shared_hashes": shared[index] if category == "ALL" else within[index],
            "sample_share": len(repos) / n, "share_ci_low": share_low, "share_ci_high": share_high,
        })
    return pd.DataFrame(rows), replicates


def project(table, populations):
    for population in populations:
        for label, column in {"count": "sample_share", "low": "share_ci_low", "high": "share_ci_high"}.items():
            table[f"projected_{label}_{population}"] = table[column] * population


def compare_labels(pred, human, pred_jk, human_jk, matched):
    columns = ["category", "repositories", "reuse_rate"]
    comparison = pred[columns].merge(human[columns], on="category", suffixes=("_predicted", "_human"))
    comparison["count_difference"] = comparison.repositories_predicted - comparison.repositories_human
    comparison["reuse_difference_pp"] = 100 * (comparison.reuse_rate_predicted - comparison.reuse_rate_human)
    width = 100 * t.ppf(.975, len(matched) - 1) * np.array([
        jackknife_se(column) for column in (pred_jk - human_jk).T
    ])
    comparison["paired_delta_ci_low_pp"] = np.where(
        width > 1e-12, np.maximum(-100, comparison.reuse_difference_pp - width), np.nan
    )
    comparison["paired_delta_ci_high_pp"] = np.where(
        width > 1e-12, np.minimum(100, comparison.reuse_difference_pp + width), np.nan
    )
    # Retain the comparator's agreement columns for historical CSV verification.
    counts = confusion(matched)
    diagonal = pd.Series(np.diag(counts), index=counts.index)
    precision = diagonal / counts.sum(axis=0).replace(0, np.nan)
    precision["unknown"] = np.nan
    comparison["precision_against_supplied_labels"] = comparison.category.map(precision)
    comparison["recall_against_supplied_labels"] = comparison.category.map(
        diagonal / counts.sum(axis=1).replace(0, np.nan)
    )
    return comparison


def verify_csv(actual, reference):
    pd.testing.assert_frame_equal(actual, pd.read_csv(reference),
                                  check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--placements", type=Path, default=PLACEMENTS)
    parser.add_argument("--sensitivity-annotations", type=Path,
                        help=f"Optional reference CSV (supplied snapshot: {ANNOTATIONS.name})")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Compare against the saved experiment's complete tables")
    args = parser.parse_args()
    design = json.loads(DESIGN.read_text())
    predictions = read_labels(args.predictions, "primary_category")
    placements = pd.read_csv(args.placements, keep_default_na=False)
    if (
        len(predictions) != design["sample_size"]
        or placements.duplicated(["file_sha", "repo_full_name"]).any()
        or placements.file_sha.str.strip().eq("").any()
        or not pd.api.types.is_integer_dtype(placements.files_in_repository)
        or placements.files_in_repository.le(0).any()
    ):
        raise ValueError("Unexpected sample size or invalid placement records")

    labels = predictions.set_index("repo_full_name").primary_category.to_dict()
    predicted, pred_jk = metrics(placements, labels)
    populations = [design["eligible_repositories_reported"], design["total_repository_records"]]
    project(predicted, populations)
    args.output.mkdir(parents=True, exist_ok=True)
    sample = args.output / "sample"
    sample.mkdir(exist_ok=True)
    per_hash = placements.groupby("file_sha").repo_full_name.nunique()
    histogram = Counter(per_hash)
    summary = {
        "source": "Exact content-hash placements in the fixed sample",
        "input": {"table_counts": {"repos": len(labels), "artifacts": int(placements.files_in_repository.sum())}},
        "metrics": histogram_metrics(histogram, int(placements.files_in_repository.sum())),
    }
    write_reuse_tables(sample, histogram, summary["metrics"])
    (sample / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    output_tables = {"predicted_category_rq1.csv": predicted}
    if args.sensitivity_annotations:
        annotations = read_labels(args.sensitivity_annotations, "human_label")
        if set(labels) != set(annotations.repo_full_name):
            raise ValueError("Prediction and sensitivity-reference IDs differ")
        matched = predictions[["repo_full_name", "primary_category"]].merge(
            annotations[["repo_full_name", "human_label"]], on="repo_full_name", validate="one_to_one"
        )
        comparator, ref_jk = metrics(placements, dict(zip(matched.repo_full_name, matched.human_label)))
        project(comparator, populations)
        output_tables["human_label_rq1_comparator.csv"] = comparator
        output_tables["label_sensitivity_comparison.csv"] = compare_labels(predicted, comparator, pred_jk, ref_jk, matched)

    for name, table in output_tables.items():
        if args.verify:
            directory = REFERENCE if name == "predicted_category_rq1.csv" else SENSITIVITY_REFERENCE
            verify_csv(table, directory / name)
        table.to_csv(args.output / name, index=False)
    if args.verify:
        expected = json.loads((REFERENCE / "sample_summary.json").read_text())
        for key, value in expected["metrics"].items():
            if not np.isclose(summary["metrics"][key], value, rtol=1e-12, atol=1e-12):
                raise ValueError(f"Sample metric mismatch: {key}")
        if summary["input"]["table_counts"] != expected["input"]["table_counts"]:
            raise ValueError("Sample row counts differ")
        for path in sample.glob("*.csv"):
            verify_csv(pd.read_csv(path), REFERENCE / f"sample_{path.name}")
    total = predicted.iloc[-1]
    print(f"{int(total.repositories):,} repositories, {int(total.shared_hashes):,} shared hashes, "
          f"{total.reuse_rate:.2%} reuse ({total.reuse_ci_low:.2%}–{total.reuse_ci_high:.2%})")


if __name__ == "__main__":
    main()
