from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from collections import defaultdict

csv.field_size_limit(2147483647)
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data" / "DuckDBAPI"))
from duckDBAPICode import open_source

FIELDS = [
    "repo_full_name", "path", "filename", "location_class",
    "file_sha", "name", "description", "content",
    "body_chars", "frontmatter_valid", "dedup_primary",
]


def bucket_for(repo, count):
    digest = hashlib.sha256(repo.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="RQ1/results/classification/v32/repository_evidence_v32_extracted.csv")
    parser.add_argument("--buckets", type=int, default=32)
    parser.add_argument("--max-skills", type=int, default=8)
    parser.add_argument("--excerpt-chars", type=int, default=1800)
    parser.add_argument("--fetch-size", type=int, default=2000)
    parser.add_argument("--only-bucket", type=int, default=None,
                        help="Process only this bucket, then stop without combining.")
    args = parser.parse_args()

    if (args.buckets < 1 or args.max_skills < 1 or args.excerpt_chars < 100
            or args.fetch_size < 1):
        parser.error("Invalid bucket, skill, excerpt, or fetch-size setting")
    if args.only_bucket is not None and not 0 <= args.only_bucket < args.buckets:
        parser.error("--only-bucket must be between 0 and buckets - 1")

    base = ROOT / "RQ1" / "results" / "classification" / "v32"
    work = base / "batched_work"
    work.mkdir(parents=True, exist_ok=True)

    output = (ROOT / args.output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")

    bucket_paths = [work / f"bucket_{i:02d}.csv" for i in range(args.buckets)]
    db_paths = [work / f"bucket_{i:02d}.sqlite" for i in range(args.buckets)]
    done_paths = [work / f"bucket_{i:02d}.done" for i in range(args.buckets)]

    # A bucket is reusable only when its completion marker and output DB exist.
    for i in range(args.buckets):
        if done_paths[i].exists() and not db_paths[i].exists():
            raise RuntimeError(f"Bucket {i} has a completion marker but no database.")

    all_repos_path = work / "all_repositories.txt"
    if not all_repos_path.exists():
        print("Streaming repository IDs and SKILL.md records from remote shards...", flush=True)

        class SourceArgs:
            source = "full"
            parquet = None

        conn, description = open_source(SourceArgs())
        writers = []
        handles = []
        repos = set()

        try:
            conn.execute("SET memory_limit = '6GB'")
            conn.execute("SET threads = 2")
            conn.execute("SET preserve_insertion_order = false")

            for path in bucket_paths:
                if path.exists():
                    raise FileExistsError(
                        f"Partial bucket file exists without repository manifest: {path}. "
                        "Preserve it and investigate before restarting."
                    )
                handle = path.open("w", encoding="utf-8", newline="")
                handles.append(handle)
                writer = csv.writer(handle)
                writer.writerow(FIELDS)
                writers.append(writer)

            query = """
                SELECT repo_full_name, path, filename, location_class,
                       file_sha, name, description, content,
                       body_chars, frontmatter_valid, dedup_primary
                FROM artifacts
                WHERE lower(filename) = 'skill.md'
                  AND file_sha IS NOT NULL
                  AND TRIM(file_sha) <> ''
            """
            cursor = conn.execute(query)
            scanned = 0

            while True:
                rows = cursor.fetchmany(args.fetch_size)
                if not rows:
                    break
                for row in rows:
                    repo = row[0]
                    if not repo:
                        continue
                    repos.add(repo)
                    writers[bucket_for(repo, args.buckets)].writerow(row)
                scanned += len(rows)
                if scanned % 100000 == 0:
                    print(f"Skill rows streamed: {scanned:,}; repositories seen: {len(repos):,}", flush=True)

            # Include repositories with no eligible SKILL.md records.
            repo_cursor = conn.execute("SELECT DISTINCT repo_full_name FROM artifacts")
            while True:
                rows = repo_cursor.fetchmany(args.fetch_size)
                if not rows:
                    break
                repos.update(row[0] for row in rows if row[0])

            all_repos_path.write_text(
                "\n".join(sorted(repos)) + "\n", encoding="utf-8"
            )
            print("Source:", description, flush=True)
            print(f"Skill rows streamed: {scanned:,}", flush=True)
            print(f"Distinct repositories: {len(repos):,}", flush=True)
        finally:
            for handle in handles:
                handle.close()
            conn.close()

    repositories = all_repos_path.read_text(encoding="utf-8").splitlines()
    repo_buckets = defaultdict(list)
    for repo in repositories:
        repo_buckets[bucket_for(repo, args.buckets)].append(repo)

    bucket_indices = (
        [args.only_bucket] if args.only_bucket is not None
        else list(range(args.buckets))
    )

    for i in bucket_indices:
        if done_paths[i].exists():
            print(f"Bucket {i + 1}/{args.buckets}: already complete; skipping", flush=True)
            continue

        print(f"Processing bucket {i + 1}/{args.buckets}...", flush=True)
        db = sqlite3.connect(db_paths[i])
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS skills (
                    repo TEXT, path TEXT, location_class TEXT, file_sha TEXT,
                    name TEXT, description TEXT, content TEXT, body_chars INTEGER,
                    frontmatter_valid INTEGER, dedup_primary INTEGER
                )
            """)
            # Rebuild an incomplete bucket from its immutable CSV source.
            db.execute("DELETE FROM skills")

            with bucket_paths[i].open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                batch = []
                for row in reader:
                    batch.append((
                        row["repo_full_name"], row["path"], row["location_class"],
                        row["file_sha"], row["name"], row["description"],
                        row["content"], int(row["body_chars"] or 0),
                        int(row["frontmatter_valid"] or 0),
                        int(row["dedup_primary"] or 0),
                    ))
                    if len(batch) >= 1000:
                        db.executemany("INSERT INTO skills VALUES (?,?,?,?,?,?,?,?,?,?)", batch)
                        batch.clear()
                if batch:
                    db.executemany("INSERT INTO skills VALUES (?,?,?,?,?,?,?,?,?,?)", batch)
            db.commit()

            db.execute("CREATE INDEX IF NOT EXISTS idx_repo_sha ON skills(repo, file_sha)")
            db.commit()

            rows = db.execute("""
                SELECT repo, path, location_class, file_sha, name, description,
                       content, body_chars, frontmatter_valid, dedup_primary
                FROM skills
                ORDER BY repo, file_sha,
                    CASE WHEN content IS NOT NULL AND TRIM(content) <> '' THEN 1 ELSE 0 END DESC,
                    dedup_primary DESC,
                    frontmatter_valid DESC,
                    CASE WHEN description IS NOT NULL AND TRIM(description) <> '' THEN 1 ELSE 0 END DESC,
                    CASE WHEN name IS NOT NULL AND TRIM(name) <> '' THEN 1 ELSE 0 END DESC,
                    body_chars DESC,
                    CASE WHEN location_class = 'canonical' THEN 1 ELSE 0 END DESC,
                    path
            """).fetchall()

            unique_by_repo = defaultdict(list)
            seen_hashes = set()
            for row in rows:
                repo, path, loc, sha, name, desc, content, chars, valid, primary = row
                key = (repo, sha)
                if key in seen_hashes:
                    continue
                seen_hashes.add(key)
                unique_by_repo[repo].append(row)

            result_path = work / f"bucket_{i:02d}_evidence.csv"
            with result_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "repo_full_name", "unique_skill_count", "named_skill_count",
                    "described_skill_count", "content_skill_count",
                    "valid_frontmatter_count", "selected_skill_count", "evidence_text"
                ])

                for repo in repo_buckets[i]:
                    skills = unique_by_repo.get(repo, [])
                    skills.sort(key=lambda r: (
                        -r[8],
                        -(1 if r[5] and r[5].strip() else 0),
                        -(1 if r[4] and r[4].strip() else 0),
                        -r[7],
                        r[1] or "",
                    ))
                    selected = skills[:args.max_skills]
                    evidence_parts = []
                    for skill in selected:
                        _, path, _, _, name, desc, content, *_ = skill
                        evidence_parts.append(
                            "Skill name: " + (name or "[unavailable]") +
                            "\nDescription: " + (desc or "[unavailable]") +
                            "\nLocation: " + (path or "[unavailable]") +
                            "\nContent excerpt:\n" +
                            ((content or "")[:args.excerpt_chars] or "[content unavailable]")
                        )

                    writer.writerow([
                        repo, len(skills),
                        sum(bool(s[4] and s[4].strip()) for s in skills),
                        sum(bool(s[5] and s[5].strip()) for s in skills),
                        sum(bool(s[6] and s[6].strip()) for s in skills),
                        sum(s[8] == 1 for s in skills),
                        len(selected),
                        "\n\n========== SKILL ==========\n".join(evidence_parts),
                    ])

            done_paths[i].write_text("complete\n", encoding="utf-8")
            print(
                f"Bucket {i + 1} complete: {len(repo_buckets[i]):,} repositories, "
                f"{len(unique_by_repo):,} with skills",
                flush=True,
            )
        finally:
            db.close()

    if args.only_bucket is not None:
        print(f"Test mode complete. Bucket {args.only_bucket} processed; "
              "final output was not created.", flush=True)
        return

    print("All buckets processed. Combining outputs...", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "repo_full_name", "unique_skill_count", "named_skill_count",
        "described_skill_count", "content_skill_count",
        "valid_frontmatter_count", "selected_skill_count", "evidence_text"
    ]

    with output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(columns)
        for i in range(args.buckets):
            part = work / f"bucket_{i:02d}_evidence.csv"
            with part.open("r", encoding="utf-8", newline="") as source:
                reader = csv.reader(source)
                next(reader)
                writer.writerows(reader)

    with output.open("r", encoding="utf-8", newline="") as handle:
        count = sum(1 for _ in csv.DictReader(handle))

    print("\nEXTRACTION SUMMARY")
    print("repositories:", f"{count:,}")
    print("expected_repositories:", f"{len(repositories):,}")
    print("output:", output)
    if count != len(repositories):
        raise RuntimeError("Repository count mismatch; do not use this output.")


if __name__ == "__main__":
    main()
