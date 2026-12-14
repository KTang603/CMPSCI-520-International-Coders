#!/usr/bin/env python3
"""Reproduce the earlier reference-label sensitivity to comparison scope and group size."""
import argparse
from collections import Counter
import math
from pathlib import Path
import random
from statistics import mean

import numpy as np
import pandas as pd
from scipy.stats import t

from analyze_predictions import ANNOTATIONS, COMPONENT, PLACEMENTS, jackknife_se, read_labels, verify_csv

REFERENCE = COMPONENT / "results/sensitivity"


def interval(estimate, deletions, n):
    se = jackknife_se(np.asarray(deletions, dtype=float))
    if not np.isfinite(se) or se <= 1e-15:
        return np.nan, np.nan
    width = t.ppf(.975, n - 1) * se
    return max(0, estimate - width), min(1, estimate + width)


def scope_rates(groups, hashes, global_degrees):
    rows = []
    for category, names in sorted(groups.items()):
        counts = Counter(sha for repo in names for sha in hashes[repo])
        within = sum(count > 1 for count in counts.values())
        estimate = within / len(counts)
        deletions = []
        for repo in names:
            denominator = len(counts) - sum(counts[sha] == 1 for sha in hashes[repo])
            numerator = within - sum(counts[sha] == 2 for sha in hashes[repo])
            deletions.append(numerator / denominator if denominator else np.nan)
        low, high = interval(estimate, deletions, len(names))
        average = [sum(global_degrees[sha] > 1 for sha in hashes[repo]) / len(hashes[repo])
                   for repo in names]
        fixed = mean(average)
        n = len(names)
        fixed_deletions = [(sum(average) - rate) / (n - 1) for rate in average] if n > 1 else [np.nan]
        fixed_low, fixed_high = interval(fixed, fixed_deletions, n)
        rows.append({
            "category": category, "repositories": n,
            "within_category_reuse": estimate, "within_ci_low": low, "within_ci_high": high,
            "mean_repo_full_reference_reuse": fixed, "full_ci_low": fixed_low, "full_ci_high": fixed_high,
        })
    return pd.DataFrame(rows)


def size_match(groups, hashes, size=50, repeats=500, seed=42):
    rng = random.Random(seed)
    rows = []
    for category, names in sorted(groups.items()):
        if len(names) < size:
            continue
        names = sorted(names)
        values = []
        for _ in range(repeats):
            counts = Counter(sha for repo in rng.sample(names, size) for sha in hashes[repo])
            values.append(sum(count > 1 for count in counts.values()) / len(counts))
        values.sort()
        rows.append({
            "scope": category, "repositories": len(names), "subsample_size": size, "draws": repeats,
            "mean_fraction_reused": mean(values), "p025": values[int(.025 * (repeats - 1))],
            "p975": values[math.ceil(.975 * (repeats - 1))],
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placements", type=Path, default=PLACEMENTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = read_labels(ANNOTATIONS, "human_label")
    placements = pd.read_csv(args.placements)
    hashes = placements.groupby("repo_full_name").file_sha.agg(set).to_dict()
    if set(hashes) != set(labels.repo_full_name):
        raise ValueError("Historical sensitivity requires all reference repositories")
    global_degrees = (placements.drop_duplicates("file_sha")
                      .set_index("file_sha").full_dataset_distinct_repositories.to_dict())
    groups = labels.groupby("human_label").repo_full_name.agg(list).to_dict()
    results = {
        "historical_scope_rates.csv": scope_rates(groups, hashes, global_degrees),
        "historical_size_matched.csv": size_match(groups, hashes),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        verify_csv(table, REFERENCE / name)
        table.to_csv(args.output / name, index=False)
    print("Verified historical within-category, fixed-reference and size-matched tables")


if __name__ == "__main__":
    main()
