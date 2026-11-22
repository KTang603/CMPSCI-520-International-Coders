#!/usr/bin/env python3
"""Find hashes from catalog-, corpus-, registry-, or collection-related repos."""
from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO_KEYWORDS = ('registry', 'corpus', 'catalog', 'collection', 'store')
REPO_KEYWORD_PATTERN = re.compile('|'.join(REPO_KEYWORDS), re.IGNORECASE)


def connect_database(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f'Dataset not found: {path}')
    if path.stat().st_size == 0:
        raise ValueError(f'Dataset is empty: {path}')
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=30)


def get_repo_hash_sharing(conn: sqlite3.Connection) -> list[dict[str, str | int]]:
    tables = {
        row[0]: {column[1] for column in conn.execute(f'PRAGMA table_info("{row[0]}")')}
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    required = {
        'artifacts': {'repo_full_name', 'file_sha'},
        'repos': {'full_name', 'description'},
    }
    issues = []
    for table, columns in required.items():
        if table not in tables:
            issues.append(f'missing table: {table}')
        else:
            missing = columns - tables[table]
            if missing:
                issues.append(f'{table}: missing columns {sorted(missing)}')
    if issues:
        raise ValueError('Schema validation failed: ' + '; '.join(issues))

    matching_repos = {}
    for full_name, description in conn.execute(
        'SELECT full_name, description FROM repos'
    ):
        full_name = full_name or ''
        description = description or ''
        matches = sorted({
            match.group(0).lower()
            for value in (full_name, description)
            for match in REPO_KEYWORD_PATTERN.finditer(value)
        })
        if matches:
            matching_repos[full_name] = matches

    repos_by_hash: dict[str, set[str]] = {}
    for file_sha, repo_name in conn.execute("""
        SELECT DISTINCT file_sha, repo_full_name
        FROM artifacts
        WHERE file_sha IS NOT NULL AND TRIM(file_sha) <> ''
          AND repo_full_name IS NOT NULL AND TRIM(repo_full_name) <> ''
        ORDER BY file_sha, repo_full_name
    """):
        repos_by_hash.setdefault(file_sha, set()).add(repo_name)

    report_rows = []
    for file_sha, repo_names in sorted(repos_by_hash.items()):
        if len(repo_names) <= 1:
            continue
        for repo_name in sorted(repo_names & matching_repos.keys()):
            report_rows.append({
                'file_sha': file_sha,
                'matching_repo': repo_name,
                'matched_keywords': '; '.join(matching_repos[repo_name]),
                'other_repo_count': len(repo_names - {repo_name}),
            })
    return report_rows


def write_report(output_path: Path, rows: list[dict[str, str | int]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        'file_sha',
        'matching_repo',
        'matched_keywords',
        'other_repo_count',
    ]
    with output_path.open('w', encoding='utf-8', newline='') as output_file:
        writer = csv.DictWriter(output_file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            'Count other repositories sharing file hashes found in '
            'registry-, corpus-, catalog-, or collection-related repositories'
        )
    )
    parser.add_argument(
        '--db',
        type=Path,
        default=ROOT / 'data' / 'raw' / 'agent_skills_sample.db',
        help='Path to the GitSkills SQLite dataset; opened read-only',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=ROOT / 'RQ2' / 'results' / 'rq2_catalog_collection_hash_sharing.csv',
        help='Destination CSV path',
    )
    args = parser.parse_args()

    try:
        with connect_database(args.db) as conn:
            rows = get_repo_hash_sharing(conn)
        write_report(args.output, rows)
        print(f'Wrote {len(rows)} matching repository/hash rows to {args.output}')
        return 0
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())