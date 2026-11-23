import sys
import json
import csv
import sqlite3
from pathlib import Path
from argparse import Namespace
from collections import Counter, defaultdict

import pandas as pd

ROOT = Path.cwd()
SAMPLE = ROOT / "RQ1/results/classification/v32/stress_test_1000_v32.csv"
DB = ROOT / "RQ1/results/classification/v32/stress_test_1000_v32.sqlite"
OUT = ROOT / "RQ1/results/classification/v32/rq1_1000"

OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str((ROOT / "data/DuckDBAPI").resolve()))
import duckDBAPICode as api


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def gini(values):
    values = sorted(float(x) for x in values)
    n = len(values)
    total = sum(values)
    if n == 0 or total == 0:
        return 0.0
    weighted_sum = sum((i + 1) * value for i, value in enumerate(values))
    return (2 * weighted_sum) / (n * total) - (n + 1) / n


def main():
    if not SAMPLE.exists():
        raise FileNotFoundError(SAMPLE)
    if not DB.exists():
        raise FileNotFoundError(DB)

    print("Loading sample repository IDs...")
    sample_df = pd.read_csv(SAMPLE)
    sample_df = sample_df[["repo_full_name"]].drop_duplicates()

    print("Loading classifier predictions...")
    sqlite_conn = sqlite3.connect(
        f"file:{DB.resolve().as_posix()}?mode=ro", uri=True
    )
    try:
        predictions = []
        for repo, payload in sqlite_conn.execute(
            "SELECT repo_full_name, payload FROM predictions"
        ):
            obj = json.loads(payload)
            predictions.append({
                "repo_full_name": repo,
                "primary_category": obj.get("primary_category", "unknown") or "unknown",
                "method": obj.get("method", ""),
                "processing_status": obj.get("processing_status", ""),
            })
    finally:
        sqlite_conn.close()

    pred_df = pd.DataFrame(predictions)
    print("Sample repositories:", len(sample_df))
    print("Classifier predictions:", len(pred_df))

    if len(sample_df) != 1000 or len(pred_df) != 1000:
        raise ValueError("Expected exactly 1,000 sample repositories and predictions.")

    if set(sample_df.repo_full_name.str.lower()) != set(
        pred_df.repo_full_name.str.lower()
    ):
        raise ValueError("Sample IDs and classifier prediction IDs do not match.")

    print("\nConnecting to remote GitSkills Parquet data...")
    conn, description = api.open_source(
        Namespace(source="full", db=None, parquet=None)
    )

    try:
        conn.register("sample_df", sample_df)
        conn.register("pred_df", pred_df)

        conn.execute("""
            CREATE TEMP TABLE sample_repos AS
            SELECT DISTINCT repo_full_name
            FROM sample_df
        """)

        conn.execute("""
            CREATE TEMP TABLE sample_categories AS
            SELECT repo_full_name, primary_category, method, processing_status
            FROM pred_df
        """)

        print("Extracting sample content-to-repository relationships...")
        conn.execute("""
            CREATE TEMP TABLE sample_content AS
            SELECT
                a.file_sha,
                a.repo_full_name,
                c.primary_category,
                c.method,
                c.processing_status
            FROM artifacts a
            INNER JOIN sample_repos s
                ON a.repo_full_name = s.repo_full_name
            INNER JOIN sample_categories c
                ON a.repo_full_name = c.repo_full_name
            WHERE a.file_sha IS NOT NULL
              AND TRIM(a.file_sha) <> ''
        """)

        matched = conn.execute("""
            SELECT COUNT(DISTINCT repo_full_name)
            FROM sample_content
        """).fetchone()[0]

        occurrences = conn.execute("""
            SELECT COUNT(*) FROM sample_content
        """).fetchone()[0]

        print("Remote source:", description)
        print("Matched repositories with valid hashes:", matched)
        print("File occurrences:", occurrences)

        # One row per unique content hash, with distinct repository count.
        content_rows = conn.execute("""
            SELECT
                file_sha,
                COUNT(*) AS file_occurrences,
                COUNT(DISTINCT repo_full_name) AS repository_count
            FROM sample_content
            GROUP BY file_sha
            ORDER BY repository_count DESC, file_sha
        """).fetchdf()

        # Repository-level category for each hash. The classifier assigns
        # one primary category per repository.
        category_rows = conn.execute("""
            SELECT
                file_sha,
                primary_category,
                COUNT(DISTINCT repo_full_name) AS repository_count
            FROM sample_content
            GROUP BY file_sha, primary_category
            ORDER BY file_sha, primary_category
        """).fetchdf()

        # Count distinct categories represented by each content hash.
        known_cross = conn.execute("""
            SELECT
                file_sha,
                COUNT(DISTINCT primary_category) AS known_category_count
            FROM sample_content
            WHERE primary_category <> 'unknown'
            GROUP BY file_sha
        """).fetchdf()

        content_rows.to_csv(OUT / "reuse_by_content.csv", index=False)
        category_rows.to_csv(OUT / "reuse_by_category.csv", index=False)
        known_cross.to_csv(OUT / "categories_per_content.csv", index=False)

        counts = content_rows["repository_count"].astype(int).tolist()
        n_hashes = len(counts)
        total_placements = sum(counts)
        extra_placements = sum(x - 1 for x in counts)
        singletons = sum(x == 1 for x in counts)
        reused = sum(x >= 2 for x in counts)

        # Top 1% by number of distinct repositories reached.
        ranked = sorted(counts, reverse=True)
        top_n = max(1, (n_hashes + 99) // 100) if n_hashes else 0
        top_values = ranked[:top_n]
        top_total_share = (
            sum(top_values) / total_placements if total_placements else 0
        )
        top_extra_share = (
            sum(x - 1 for x in top_values) / extra_placements
            if extra_placements else 0
        )

        category_counts = Counter(pred_df.primary_category)
        method_counts = Counter(pred_df.method)
        status_counts = Counter(pred_df.processing_status)

        cross_counts = Counter(
            int(x) for x in known_cross["known_category_count"].tolist()
        )

        # Per-category reuse distribution. Unknown is kept in the output
        # but clearly separated from known categories.
        category_summary = []
        for category, group in category_rows.groupby("primary_category"):
            values = group["repository_count"].astype(int).tolist()
            category_summary.append({
                "category": category,
                "unique_contents_present": len(values),
                "content_hashes_in_2plus_repositories": sum(x >= 2 for x in values),
                "fraction_content_reused_within_category": (
                    sum(x >= 2 for x in values) / len(values) if values else 0
                ),
                "total_distinct_repository_content_placements": sum(values),
                "gini_reuse_concentration": gini(values),
            })

        category_summary.sort(key=lambda x: x["category"])
        write_csv(
            OUT / "category_reuse_summary.csv",
            category_summary,
            [
                "category",
                "unique_contents_present",
                "content_hashes_in_2plus_repositories",
                "fraction_content_reused_within_category",
                "total_distinct_repository_content_placements",
                "gini_reuse_concentration",
            ],
        )

        summary = {
            "analysis_scope": "1,000-repository stress-test sample only",
            "remote_source": description,
            "sample_repositories": len(sample_df),
            "matched_repositories_with_valid_hashes": int(matched),
            "file_occurrences": int(occurrences),
            "unique_content_hashes": int(n_hashes),
            "distinct_repository_content_placements": int(total_placements),
            "within_sample_extra_placements_beyond_first": int(extra_placements),
            "singleton_content_hashes": int(singletons),
            "singleton_fraction": singletons / n_hashes if n_hashes else 0,
            "content_hashes_in_2plus_repositories": int(reused),
            "fraction_contents_in_2plus_repositories": reused / n_hashes if n_hashes else 0,
            "maximum_repositories_for_one_content_hash": max(counts) if counts else 0,
            "gini_reuse_concentration": gini(counts),
            "top_1pct_hash_count": int(top_n),
            "top_1pct_share_of_distinct_repository_placements": top_total_share,
            "top_1pct_share_of_extra_repository_placements": top_extra_share,
            "known_category_count_distribution_per_content": {
                str(k): int(v) for k, v in sorted(cross_counts.items())
            },
            "classifier_primary_category_counts": dict(category_counts),
            "classifier_method_counts": dict(method_counts),
            "classifier_processing_status_counts": dict(status_counts),
            "classification_caveat": (
                "Category-level results are exploratory. LLM predictions are "
                "unvalidated and unknown repositories are retained separately."
            ),
        }

        with (OUT / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        distribution = (
            content_rows.groupby("repository_count")
            .agg(
                unique_contents=("file_sha", "count"),
                file_occurrences=("file_occurrences", "sum"),
            )
            .reset_index()
            .sort_values("repository_count")
        )
        distribution.to_csv(OUT / "reuse_distribution.csv", index=False)

        top = content_rows.head(100)
        top.to_csv(OUT / "top_reused.csv", index=False)

        print("\nRQ1 SAMPLE ANALYSIS COMPLETE")
        print("Output directory:", OUT)
        print(json.dumps(summary, indent=2))

    finally:
        conn.close()


if __name__ == "__main__":
    main()
