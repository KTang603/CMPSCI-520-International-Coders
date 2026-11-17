#!/usr/bin/env python3
"""Reproducible GitSkills SQLite analysis for the MSR 2027 RQ2.

The source dataset is opened read-only and is never modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

REQUIRED_COLUMNS = {
    'artifacts': {'repo_full_name', 'path', 'filename', 'file_sha'},
    'repos': {'full_name'},
    'artifact_siblings': {'repo_full_name', 'artifact_path'},
    'mining_runs': set(),
}


def connect_database(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}\nSee README.md for downloading the sample.")
    if path.stat().st_size == 0:
        raise ValueError(f"Dataset is empty: {path}")
    conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA temp_store = FILE')
    return conn


def schema(conn: sqlite3.Connection) -> dict[str, list[str]]:
    names = [row['name'] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")]
    return {name: [x['name'] for x in conn.execute(f'PRAGMA table_info("{name}")')]
            for name in names}


def check_schema(conn: sqlite3.Connection) -> dict[str, list[str]]:
    actual = schema(conn)
    issues = []
    for table, required in REQUIRED_COLUMNS.items():
        if table not in actual:
            issues.append(f'missing table: {table}')
        else:
            missing = required - set(actual[table])
            if missing:
                issues.append(f'{table}: missing columns {sorted(missing)}')
    if issues:
        raise ValueError('Schema validation failed: ' + '; '.join(issues))
    return actual


def inspect(conn: sqlite3.Connection) -> dict:
    tables = check_schema(conn)
    return {
        'tables': {name: {'columns': columns,
                          'rows': conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]}
                   for name, columns in tables.items()},
        'distinct_content_hashes': conn.execute(
            'SELECT COUNT(DISTINCT file_sha) FROM artifacts').fetchone()[0],
        'dataset_note': 'Hashes identify byte-identical content, not how it moved between repositories.',
    }


def validate(conn: sqlite3.Connection) -> dict:
    check_schema(conn)
    return {
        'file_occurrences': conn.execute('SELECT COUNT(*) FROM artifacts').fetchone()[0],
        'distinct_content_hashes': conn.execute(
            'SELECT COUNT(DISTINCT file_sha) FROM artifacts').fetchone()[0],
        'repositories': conn.execute('SELECT COUNT(*) FROM repos').fetchone()[0],
        'empty_hashes': conn.execute(
            "SELECT COUNT(*) FROM artifacts WHERE file_sha IS NULL OR TRIM(file_sha) = ''"
        ).fetchone()[0],
        'history_fetched_column_available': 'history_fetched' in schema(conn)['artifacts'],
    }


def analyze_rq2(conn: sqlite3.Connection, output_dir: Path) -> dict:
    tables = check_schema(conn)
    artifact_columns = set(tables['artifacts'])
    output_dir.mkdir(parents=True, exist_ok=True)

    def field(name: str) -> str:
        return f'a."{name}"' if name in artifact_columns else "''"

    rows = conn.execute(f'''
        SELECT a.file_sha, a.repo_full_name, a.path, a.filename,
               {field('location_class')} AS location_class,
               {field('first_commit_at')} AS first_commit_at,
               {field('last_commit_at')} AS last_commit_at,
               {field('first_commit_message')} AS first_commit_message,
               {field('last_commit_message')} AS last_commit_message,
               {field('history_fetched')} AS history_fetched,
               {field('sibling_count')} AS sibling_count,
               {field('has_scripts')} AS has_scripts,
               {field('has_references')} AS has_references,
               g.copy_count, g.repository_count, g.earliest_commit
        FROM artifacts a
        JOIN (
            SELECT file_sha, COUNT(*) AS copy_count,
                   COUNT(DISTINCT repo_full_name) AS repository_count,
                   MIN(NULLIF(first_commit_at, '')) AS earliest_commit
            FROM artifacts
            WHERE file_sha IS NOT NULL AND TRIM(file_sha) <> ''
            GROUP BY file_sha
        ) g ON g.file_sha = a.file_sha
        ORDER BY a.file_sha, a.repo_full_name, a.path
    ''').fetchall()

    output = output_dir / 'rq2_skill_evidence.csv'
    header = [
        'file_sha', 'repo_full_name', 'path', 'filename', 'location_class',
        'first_commit_at', 'last_commit_at', 'first_commit_message',
        'last_commit_message', 'history_fetched', 'sibling_count',
        'has_scripts', 'has_references', 'identical_copy_count',
        'repositories_with_identical_content', 'earliest_observed_commit',
        'earliest_repository_candidate', 'mechanism_candidate', 'evidence',
    ]
    mechanism_counts = {}
    with output.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            data = dict(row)
            messages = ' '.join(str(data[key] or '') for key in
                                ('first_commit_message', 'last_commit_message')).lower()
            path = str(data['path']).lower()
            clues = []
            mechanism = 'unknown'
            if any(word in messages or word in path
                   for word in ('catalog', 'marketplace', 'registry')):
                mechanism = 'catalog_candidate'
                clues.append('catalog/marketplace/registry wording in path or commit message')
            elif any(word in messages or word in path
                     for word in ('scaffold', 'template', 'generated', 'generator')):
                mechanism = 'scaffolding_candidate'
                clues.append('scaffold/template/generator wording in path or commit message')
            elif any(word in messages for word in ('copied from', 'copy from', 'ported from')):
                mechanism = 'direct_addition_candidate'
                clues.append('copy/port wording in commit message')
            else:
                clues.append('no explicit mechanism signal in available path or commit messages')
            if data['repository_count'] > 1:
                clues.append('identical content occurs in multiple repositories; transfer direction unproven')
            if data['has_scripts'] or data['has_references']:
                clues.append('skill bundle includes scripts or references; not proof of scaffolding')
            is_earliest = bool(data['earliest_commit'] and
                               data['first_commit_at'] == data['earliest_commit'])
            writer.writerow([
                data['file_sha'], data['repo_full_name'], data['path'], data['filename'],
                data['location_class'], data['first_commit_at'], data['last_commit_at'],
                data['first_commit_message'], data['last_commit_message'],
                data['history_fetched'], data['sibling_count'], data['has_scripts'],
                data['has_references'], data['copy_count'], data['repository_count'],
                data['earliest_commit'], is_earliest, mechanism, '; '.join(clues),
            ])
            mechanism_counts[mechanism] = mechanism_counts.get(mechanism, 0) + 1

    summary = {
        'skill_occurrences_with_valid_hash': len(rows),
        'mechanism_candidate_occurrences': mechanism_counts,
        'history_fetched_occurrences': sum(
            1 for row in rows if row['history_fetched'] in (1, '1', True)),
        'limitations': [
            'Mechanism labels are keyword-based candidates from paths and available commit messages, not verified causes.',
            'Identical hashes show identical bytes, not whether transfer was direct, catalog-mediated, or generated.',
            'Earliest observed commit is a possible origin clue, not proof; histories are sampled and track current paths.',
            'Catalog and scaffolding evidence require inspecting repository manifests, documentation, and generator files.',
            'Counts describe the available sample and must not be interpreted as full-dataset prevalence.',
        ],
        'output': output.name,
    }
    (output_dir / 'rq2_summary.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description='GitSkills CS520 RQ2 analysis')
    parser.add_argument('--db', type=Path, default=Path('data/raw/agent_skills_sample.db'),
                        help='Path to supplied SQLite dataset; opened read-only')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('inspect', help='Print table names, columns, and row counts')
    sub.add_parser('validate', help='Check schema, hashes, and history-field availability')
    rq2 = sub.add_parser('rq2', help='Export candidate evidence about skill-transfer mechanisms')
    rq2.add_argument('--output-dir', type=Path, default=Path('outputs/rq2'))
    args = parser.parse_args()
    try:
        with connect_database(args.db) as conn:
            if args.command == 'inspect':
                result = inspect(conn)
            elif args.command == 'validate':
                result = validate(conn)
            else:
                result = analyze_rq2(conn, args.output_dir)
            print(json.dumps(result, indent=2))
        return 0
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
