#!/usr/bin/env python3
"""Full GitSkills RQ1: exact-content reuse concentration from local SQLite.

No third-party dependency for analysis. matplotlib optional for figures.
Input database is always opened read-only. Outputs are streamed to CSV/gzip.
If --labels is supplied, classify-only analyses are performed on validated labels.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import heapq
from itertools import combinations
import json
import math
from pathlib import Path
import sqlite3
import sys

EXPECTED_FULL = {"artifacts": 3797117, "repos": 282200,
                 "artifact_siblings": 7264865, "mining_runs": 7}
NEEDED = {
    "artifacts": {"repo_full_name", "file_sha", "path", "filename", "location_class", "dedup_primary"},
    "repos": {"full_name", "description", "language", "stars", "forks", "is_fork", "license", "metadata_fetched"},
}


def connect_read_only(db_file: Path) -> sqlite3.Connection:
    if not db_file.is_file() or db_file.stat().st_size == 0:
        raise FileNotFoundError(f"SQLite database does not exist or is empty: {db_file}")
    con = sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    con.execute("PRAGMA query_only=ON")
    con.execute("PRAGMA temp_store=FILE")
    con.execute("PRAGMA cache_size=-65536")
    for table, required in NEEDED.items():
        cols = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        if not required <= cols:
            con.close()
            raise ValueError(f"{table} columns missing: {sorted(required - cols)}")
    return con


def csv_stream(path: Path, header, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for record in records:
            w.writerow(record)


def clean_hashes(con):
    return "file_sha IS NOT NULL AND trim(file_sha) <> '' AND repo_full_name IS NOT NULL AND trim(repo_full_name) <> ''"


def top_share(dist, n, percentile, extra=True):
    count = max(1, math.ceil(n * percentile))
    remain, values = count, 0
    for repo_count in sorted(dist, reverse=True):
        k = min(remain, dist[repo_count])
        values += k * (max(repo_count - 1, 0) if extra else repo_count)
        remain -= k
        if not remain:
            break
    return count, values


def gini(dist, transform):
    # Weighted Gini from a histogram, so millions of rows never enter Python memory.
    n = sum(dist.values())
    if not n:
        return 0.0
    total = sum(transform(key) * count for key, count in dist.items())
    if not total:
        return 0.0
    rank, weighted_sum = 0, 0
    for key, count in sorted(dist.items()):
        v = transform(key)
        weighted_sum += v * (count * (2 * rank + count - n))
        rank += count
    return weighted_sum / (n * total)


def draw_figures(hist, output: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ["matplotlib unavailable: CSV figures remain reproducible"]
    names = []
    x = [k for k, v in sorted(hist.items()) if k > 0 and v > 0]
    y = [hist[k] for k in x]
    if x:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(x, y, s=14)
        ax.set(xscale="log", yscale="log", xlabel="Distinct repositories per content hash",
               ylabel="Number of distinct contents", title="GitSkills RQ1: Full reuse distribution")
        fig.tight_layout()
        file = output / "reuse_distribution.png"
        fig.savefig(file, dpi=200)
        plt.close(fig)
        names.append(file.name)
    n = sum(hist.values())
    total = sum((k - 1) * count for k, count in hist.items())
    if n and total:
        accumulated_n = 0
        accumulated_extra = 0
        px, py = [0], [0]
        for k, count in sorted(hist.items()):
            accumulated_n += count
            accumulated_extra += count * (k - 1)
            px.append(accumulated_n / n)
            py.append(accumulated_extra / total)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(px, py, label="Observed")
        ax.plot([0, 1], [0, 1], linestyle="--", label="Equal concentration")
        ax.set(xlabel="Cumulative share of contents (least reused first)",
               ylabel="Cumulative share of additional repo placements",
               title="GitSkills RQ1: Lorenz curve")
        ax.legend()
        fig.tight_layout()
        file = output / "lorenz_curve.png"
        fig.savefig(file, dpi=200)
        plt.close(fig)
        names.append(file.name)
    return names


def read_labels(path: Path):
    labels = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"repo_full_name", "category"} <= set(reader.fieldnames):
            raise ValueError("Labels CSV must contain repo_full_name,category columns")
        for row in reader:
            name, category = (row.get("repo_full_name") or "").strip(), (row.get("category") or "").strip()
            if not name or not category or category.casefold() in {"unknown", "unclassified", "other/unknown"}:
                continue
            if name in labels and labels[name] != category:
                raise ValueError(f"Conflicting labels for repository: {name}")
            labels[name] = category
    return labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, required=True, help="Path to full SQLite release")
    ap.add_argument("--output-dir", type=Path, default=Path("RQ1/results/full"))
    ap.add_argument("--labels", type=Path, help="Optional verified repo_full_name,category CSV")
    ap.add_argument("--expected-full", action="store_true", help="Require official full-release table sizes")
    args = ap.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    print(f"Opening {args.db} read-only...", flush=True)
    db = connect_read_only(args.db)
    try:
        print("Auditing dataset tables...", flush=True)
        table_counts = {}
        for table in ["artifacts", "repos", "artifact_siblings", "mining_runs"]:
            table_counts[table] = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if args.expected_full:
            mismatches = {key: [EXPECTED_FULL[key], table_counts[key]] for key in EXPECTED_FULL
                          if table_counts[key] != EXPECTED_FULL[key]}
            if mismatches:
                raise ValueError(f"Full release verification failed: {mismatches}")
        where = clean_hashes(db)
        quality = db.execute(f"""
            SELECT COUNT(*), SUM(CASE WHEN file_sha IS NULL OR trim(file_sha) = '' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN repo_full_name IS NULL OR trim(repo_full_name) = '' THEN 1 ELSE 0 END),
                   SUM(CASE WHEN dedup_primary = 1 THEN 1 ELSE 0 END)
            FROM artifacts
        """).fetchone()
        audit = {"db_path": str(args.db.resolve()), "db_bytes": args.db.stat().st_size,
                 "table_counts": table_counts, "empty_hash_rows": quality[1] or 0,
                 "empty_repo_rows": quality[2] or 0, "dedup_primary_rows": quality[3] or 0}
        csv_stream(output / "filename_variants.csv", ["filename", "occurrences"],
                   db.execute("SELECT filename, COUNT(*) FROM artifacts GROUP BY filename ORDER BY COUNT(*) DESC"))

        print("Grouping all content hashes (exact byte identity)...", flush=True)
        # Streaming the SQL result avoids materializing 1.88M hashes in Python.
        hist = Counter()
        stats = {"unique_hashes": 0, "file_occurrences": 0, "placements": 0, "extra_placements": 0,
                 "multi_repo_hashes": 0, "maximum_repo_count": 0}
        leaders = []
        with (output / "reuse_by_content.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["file_sha", "file_occurrences", "distinct_repositories", "extra_repo_placements"])
            query = f"""SELECT file_sha, COUNT(*) AS occurrences, COUNT(DISTINCT repo_full_name) AS repos
                        FROM artifacts WHERE {where} GROUP BY file_sha"""
            for sha, occ, nrepo in db.execute(query):
                stats["unique_hashes"] += 1
                if stats["unique_hashes"] % 200000 == 0:
                    print(f"  Processed {stats['unique_hashes']:,} distinct contents...", flush=True)
                stats["file_occurrences"] += occ
                stats["placements"] += nrepo
                stats["extra_placements"] += nrepo - 1
                stats["multi_repo_hashes"] += nrepo >= 2
                stats["maximum_repo_count"] = max(stats["maximum_repo_count"], nrepo)
                hist[nrepo] += 1
                writer.writerow([sha, occ, nrepo, nrepo - 1])
                candidate = (nrepo, sha, occ)
                if len(leaders) < 100:
                    heapq.heappush(leaders, candidate)
                elif candidate > leaders[0]:
                    heapq.heapreplace(leaders, candidate)
        n = stats["unique_hashes"]
        if not n:
            raise ValueError("No valid content hashes found")
        leaders = sorted(leaders, reverse=True)
        csv_stream(output / "top_reused.csv", ["file_sha", "distinct_repositories", "file_occurrences"],
                   [(sha, r, occ) for r, sha, occ in leaders])
        csv_stream(output / "reuse_distribution.csv", ["distinct_repositories", "unique_contents"], sorted(hist.items()))
        tail = 0
        ccdf = []
        for count in sorted(hist, reverse=True):
            tail += hist[count]
            ccdf.append((count, tail, tail / n))
        csv_stream(output / "reuse_ccdf.csv", ["at_least_repositories", "contents", "fraction_contents"], reversed(ccdf))
        concentration = []
        for p in (0.001, 0.01, 0.05, 0.10, 0.20):
            count, extra = top_share(hist, n, p)
            _, placements = top_share(hist, n, p, extra=False)
            concentration.append((p, count, extra, extra / stats["extra_placements"] if stats["extra_placements"] else 0,
                                  placements, placements / stats["placements"] if stats["placements"] else 0))
        csv_stream(output / "concentration.csv", ["top_fraction", "content_count", "extra_placements",
                                                  "share_extra_placements", "repo_placements", "share_repo_placements"], concentration)
        stats["gini_extra_placements"] = gini(hist, lambda k: k - 1)
        stats["gini_repo_placements"] = gini(hist, lambda k: k)
        stats["fraction_reused_across_repositories"] = stats["multi_repo_hashes"] / n
        stats["duplicate_occurrences_beyond_first"] = stats["file_occurrences"] - n
        stats["duplicate_file_fraction"] = (stats["file_occurrences"] - n) / stats["file_occurrences"]
        stats["top_1pct_share_of_extra_placements"] = concentration[1][3]

        labels = read_labels(args.labels) if args.labels else {}
        print("Exporting repository metadata and classification inputs...", flush=True)
        labeled_repos_in_dataset = 0
        with (output / "repository_classification_inputs.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["repo_full_name", "description", "language", "stars", "forks", "is_fork", "license", "metadata_fetched", "category"])
            for row in db.execute("""SELECT full_name, description, language, stars, forks, is_fork, license, metadata_fetched
                                     FROM repos ORDER BY full_name"""):
                cat = labels.get(row[0], "")
                labeled_repos_in_dataset += bool(cat)
                w.writerow(tuple(row) + (cat,))
        csv_stream(output / "repository_reuse.csv", ["repo_full_name", "file_occurrences", "unique_hashes"],
                   db.execute(f"""SELECT repo_full_name, COUNT(*), COUNT(DISTINCT file_sha)
                                 FROM artifacts WHERE {where} GROUP BY repo_full_name
                                 ORDER BY repo_full_name"""))
        csv_stream(output / "location_summary.csv", ["location_class", "file_occurrences", "unique_hashes", "repositories"],
                   db.execute(f"""SELECT location_class, COUNT(*), COUNT(DISTINCT file_sha), COUNT(DISTINCT repo_full_name)
                                 FROM artifacts WHERE {where} GROUP BY location_class"""))
        csv_stream(output / "fork_summary.csv", ["is_fork", "file_occurrences", "unique_hashes", "repositories"],
                   db.execute(f"""SELECT r.is_fork, COUNT(*), COUNT(DISTINCT a.file_sha), COUNT(DISTINCT a.repo_full_name)
                                 FROM artifacts a JOIN repos r ON a.repo_full_name = r.full_name
                                 WHERE a.file_sha IS NOT NULL AND trim(a.file_sha) <> ''
                                 GROUP BY r.is_fork"""))

        # Export deduplicated hash / repo placement records, sorted by hash, for
        # independent category recomputation and manual verification.
        print("Exporting exact hash-to-repository placements (gzip)...", flush=True)
        category_stats = defaultdict(lambda: {"hashes": 0, "reused_hashes": 0, "placements": 0, "extra_placements": 0})
        cross_categories = Counter()
        selected = {sha for _, sha, _ in leaders[:25]}
        manual = []
        selected_singletons = set()
        with gzip.open(output / "content_repository_placements.csv.gz", "wt", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file_sha", "repo_full_name", "files_in_repository", "example_path", "example_location_class"])
            prior_sha, cats = None, Counter()

            def flush_category(hash_value):
                if not labels or hash_value is None:
                    return
                for category, c in cats.items():
                    row = category_stats[category]
                    row["hashes"] += 1
                    row["placements"] += c
                    row["extra_placements"] += max(c - 1, 0)
                    row["reused_hashes"] += c >= 2
                for a, b in combinations(sorted(cats), 2):
                    cross_categories[(a, b)] += 1

            query = f"""SELECT file_sha, repo_full_name, COUNT(*) AS files_in_repository,
                               MIN(path), MIN(location_class)
                        FROM artifacts WHERE {where}
                        GROUP BY file_sha, repo_full_name ORDER BY file_sha, repo_full_name"""
            group_count = 0
            for sha, repo, same_repo_files, example_path, loc in db.execute(query):
                if sha != prior_sha:
                    flush_category(prior_sha)
                    cats = Counter()
                    prior_sha = sha
                w.writerow((sha, repo, same_repo_files, example_path, loc))
                group_count += 1
                cat = labels.get(repo)
                if cat:
                    cats[cat] += 1
                if sha in selected and sum(s[0] == sha for s in manual) < 3:
                    manual.append((sha, repo, example_path, "top_25_reused"))
                # Reproducible, sparse audits of singleton or rare skills, no random module state.
                if len(selected_singletons) < 30 and sha not in selected_singletons:
                    if int(hashlib.sha256(sha.encode()).hexdigest()[:8], 16) % 100000 < 10:
                        selected_singletons.add(sha)
                        manual.append((sha, repo, example_path, "deterministic_random_hash"))
            flush_category(prior_sha)
        if group_count != stats["placements"]:
            raise RuntimeError(f"Data integrity problem: {group_count} grouped placements != {stats['placements']}")
        csv_stream(output / "manual_review_candidates.csv", ["file_sha", "repo_full_name", "path", "selection"], manual)
        if args.labels:
            csv_stream(output / "category_summary.csv", ["category", "unique_hashes", "reused_hashes_within_category",
                                                         "repo_placements", "extra_placements_within_category"],
                       [(cat, data["hashes"], data["reused_hashes"], data["placements"], data["extra_placements"])
                        for cat, data in sorted(category_stats.items())])
            csv_stream(output / "cross_category_shared_contents.csv", ["category_a", "category_b", "shared_content_hashes"],
                       [(a, b, n) for (a, b), n in sorted(cross_categories.items())])

        figures = draw_figures(hist, output)
        audit["dedup_representatives_match_unique_hashes"] = (audit["dedup_primary_rows"] == stats["unique_hashes"])
        audit["total_artifacts_match_valid_occurrences"] = (table_counts["artifacts"] == stats["file_occurrences"])
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "All valid artifact rows from local GitSkills SQLite release",
            "input": audit, "metrics": stats, "figures": figures,
            "classification": {"labels_provided": bool(args.labels),
                               "labeled_repositories_in_file": len(labels),
                               "labeled_repositories_in_dataset": labeled_repos_in_dataset,
                               "repository_label_coverage": labeled_repos_in_dataset / table_counts["repos"] if table_counts["repos"] else 0,
                               "status": "category comparisons generated" if args.labels else "awaiting validated repository labels"},
            "limitations": ["Exact-content (git blob SHA) matching, not semantic similarity",
                            "Additional placements are not proven copy events or copying direction",
                            "Snapshot does not cover every public GitHub repository",
                            "Repository types require a separate validated classification step"],
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Outputs: {output.resolve()}", flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as e:
        print(f"RQ1 failed: {e}", file=sys.stderr)
        sys.exit(1)
