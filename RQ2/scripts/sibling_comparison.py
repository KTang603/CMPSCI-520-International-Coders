#!/usr/bin/env python3
"""Compare sibling hashes for artifacts shared across GitSkills repositories."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
import sqlite3
import sys
from pathlib import Path

REQUIRED_COLUMNS = {
    'artifacts': {'repo_full_name', 'path', 'file_sha'},
    'artifact_siblings': {'repo_full_name', 'artifact_path', 'entry_sha'},
}


def connect_database(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f'Dataset not found: {path}')
    if path.stat().st_size == 0:
        raise ValueError(f'Dataset is empty: {path}')
    conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=30)
    conn.execute('PRAGMA temp_store = FILE')
    return conn


def check_schema(conn: sqlite3.Connection) -> None:
    tables = {
        row[0]: {column[1] for column in conn.execute(f'PRAGMA table_info("{row[0]}")')}
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    issues = []
    for table, required in REQUIRED_COLUMNS.items():
        if table not in tables:
            issues.append(f'missing table: {table}')
        else:
            missing = required - tables[table]
            if missing:
                issues.append(f'{table}: missing columns {sorted(missing)}')
    if issues:
        raise ValueError('Schema validation failed: ' + '; '.join(issues))


def get_average_sibling_similarity_by_file_sha(
    conn: sqlite3.Connection,
) -> dict[str, tuple[int, int, float | str]]:
    """Map shared hashes to repo counts and average pairwise Jaccard similarity."""
    check_schema(conn)
    shared_hashes = conn.execute("""
        SELECT file_sha, COUNT(DISTINCT repo_full_name) AS repo_count
        FROM artifacts
        WHERE file_sha IS NOT NULL AND TRIM(file_sha) <> ''
        GROUP BY file_sha
        HAVING COUNT(DISTINCT repo_full_name) > 1
        ORDER BY file_sha
    """)
    similarities: dict[str, tuple[int, int, float | str]] = {
        row[0]: (row[1], 0, 'undeterminable') for row in shared_hashes
    }

    rows = conn.execute("""
        SELECT DISTINCT a.file_sha, a.repo_full_name, s.entry_sha
        FROM artifacts AS a
        JOIN artifact_siblings AS s
          ON s.repo_full_name = a.repo_full_name
         AND s.artifact_path = a.path
        WHERE a.file_sha IS NOT NULL AND TRIM(a.file_sha) <> ''
          AND s.entry_sha IS NOT NULL AND TRIM(s.entry_sha) <> ''
        ORDER BY a.file_sha, a.repo_full_name, s.entry_sha
    """)

    sibling_hashes_by_file: dict[str, dict[str, set[str]]] = {}
    for file_sha, repo_name, entry_sha in rows:
        sibling_hashes_by_file.setdefault(file_sha, {}).setdefault(repo_name, set()).add(entry_sha)

    for file_sha, repo_siblings in sibling_hashes_by_file.items():
        if file_sha not in similarities:
            continue
        repo_count, _, _ = similarities[file_sha]
        if len(repo_siblings) < 2:
            similarities[file_sha] = (repo_count, len(repo_siblings), 'undeterminable')
            continue
        pairwise_scores = []
        for (_, sibling_hashes_a), (_, sibling_hashes_b) in combinations(
            sorted(repo_siblings.items()), 2
        ):
            union = sibling_hashes_a | sibling_hashes_b
            pairwise_scores.append(len(sibling_hashes_a & sibling_hashes_b) / len(union))
        similarities[file_sha] = (
            repo_count,
            len(repo_siblings),
            sum(pairwise_scores) / len(pairwise_scores),
        )
    return similarities


def write_similarity_csv(
    output_path: Path, similarities: dict[str, tuple[int, int, float | str]]
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8', newline='') as output_file:
        writer = csv.writer(output_file)
        writer.writerow([
            'file_sha',
            'repo_count',
            'repos_with_siblings',
            'average_sibling_similarity',
        ])
        for file_sha, (repo_count, repos_with_siblings, similarity) in similarities.items():
            writer.writerow([file_sha, repo_count, repos_with_siblings, similarity])


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Compare sibling hashes for artifacts shared across repositories'
    )
    parser.add_argument(
        '--db',
        type=Path,
        default=Path('data/raw/agent_skills_sample.db'),
        help='Path to the GitSkills SQLite dataset; opened read-only',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('RQ2/results/rq2_sibling_similarity.csv'),
        help='Destination CSV path',
    )
    args = parser.parse_args()

    try:
        with connect_database(args.db) as conn:
            average_similarity_by_file_sha = get_average_sibling_similarity_by_file_sha(conn)
        write_similarity_csv(args.output, average_similarity_by_file_sha)
        print(f'Wrote {len(average_similarity_by_file_sha)} file_sha values to {args.output}')

        return 0
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
