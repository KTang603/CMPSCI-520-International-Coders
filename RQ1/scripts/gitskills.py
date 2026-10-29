#!/usr/bin/env python3
"""Reproducible GitSkills SQLite analysis (CS520 / MSR 2027 RQ1).

Uses only the Python standard library for data analysis; matplotlib is optional.
The source dataset is opened read-only and is never modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_COLUMNS = {
    'artifacts': {'repo_full_name', 'path', 'filename', 'file_sha', 'dedup_primary'},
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
    names = [row['name'] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    return {name: [x['name'] for x in conn.execute(f'PRAGMA table_info("{name}")')] for name in names}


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
        'tables': {name: {'columns': columns, 'rows': conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]}
                   for name, columns in tables.items()},
        'distinct_content_hashes': conn.execute('SELECT COUNT(DISTINCT file_sha) FROM artifacts').fetchone()[0],
        'dataset_note': 'File occurrences are distinct from unique content hashes and distinct repositories.'
    }


def validate(conn: sqlite3.Connection) -> dict:
    check_schema(conn)
    results = {
        'file_occurrences': conn.execute('SELECT COUNT(*) FROM artifacts').fetchone()[0],
        'distinct_content_hashes': conn.execute('SELECT COUNT(DISTINCT file_sha) FROM artifacts').fetchone()[0],
        'representative_rows': conn.execute('SELECT COUNT(*) FROM artifacts WHERE dedup_primary=1').fetchone()[0],
        'repositories': conn.execute('SELECT COUNT(*) FROM repos').fetchone()[0],
        'empty_hashes': conn.execute("SELECT COUNT(*) FROM artifacts WHERE file_sha IS NULL OR TRIM(file_sha) = ''").fetchone()[0],
        'unmatched_repositories': conn.execute('''
            SELECT COUNT(*) FROM artifacts a LEFT JOIN repos r ON a.repo_full_name=r.full_name
            WHERE r.full_name IS NULL
        ''').fetchone()[0],
    }
    results['representative_invariant_holds'] = (
        results['representative_rows'] == results['distinct_content_hashes']
    )
    results['warnings'] = []
    if results['empty_hashes']:
        results['warnings'].append('Some artifact rows lack content hashes; RQ1 will exclude those rows.')
    if results['unmatched_repositories']:
        results['warnings'].append('Some artifact repositories have no matching row in repos.')
    if not results['representative_invariant_holds']:
        results['warnings'].append('Unexpected number of dedup_primary rows; check provenance/schema before analysis.')
    return results


def write_csv(filename: Path, header: list[str], rows) -> None:
    with filename.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            writer.writerow(list(row))


def plot_distribution(histogram: list[tuple[int, int]], output_path: Path) -> str:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return 'Plot skipped (optional package matplotlib is not installed).'
    values = [(repo_count, n) for repo_count, n in histogram if repo_count > 0 and n > 0]
    if not values:
        return 'Plot skipped (no data).'
    x, y = zip(*values)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, s=23, alpha=0.8)
    ax.set(xscale='log', yscale='log', xlabel='Distinct repositories per content hash (log scale)',
           ylabel='Number of unique content hashes (log scale)', title='GitSkills — RQ1 Reuse Distribution')
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return f'Created {output_path.name}'


def analyze_rq1(conn: sqlite3.Connection, output_dir: Path, only_skill_filename: bool = False) -> dict:
    """Counts exact byte-identical skill contents and distinct *repositories* per hash.

    A repo containing a hash twice counts as one reuse destination.
    The author's 50.5% duplicate-file metric is different from cross-repository reuse.
    """
    check_schema(conn)
    output_dir.mkdir(parents=True, exist_ok=True)
    predicate = ("file_sha IS NOT NULL AND TRIM(file_sha) <> '' "
                 + ("AND filename COLLATE NOCASE = 'SKILL.md'" if only_skill_filename else ''))

    # Temporary aggregate rather than loading millions of hashes into a Python list.
    conn.execute('DROP TABLE IF EXISTS temp.reuse_groups')
    conn.execute(f'''CREATE TEMP TABLE reuse_groups AS
        SELECT file_sha, COUNT(*) AS occurrences,
               COUNT(DISTINCT repo_full_name) AS repository_count
        FROM artifacts WHERE {predicate}
        GROUP BY file_sha''')
    conn.execute('CREATE INDEX temp.idx_reuse_repo_count ON reuse_groups(repository_count DESC)')

    total_groups, occurrences, placements, extra_placements, multiple_repo_groups, max_repos = conn.execute('''
        SELECT COUNT(*), COALESCE(SUM(occurrences),0), COALESCE(SUM(repository_count),0),
               COALESCE(SUM(repository_count - 1),0),
               COALESCE(SUM(CASE WHEN repository_count >= 2 THEN 1 ELSE 0 END),0),
               COALESCE(MAX(repository_count),0)
        FROM reuse_groups''').fetchone()
    if total_groups == 0:
        raise ValueError('No valid content hashes; cannot calculate reuse distribution.')

    write_csv(output_dir / 'reuse_by_content.csv', ['file_sha', 'file_occurrences', 'distinct_repositories'],
              conn.execute('SELECT file_sha, occurrences, repository_count FROM reuse_groups ORDER BY file_sha'))
    hist_rows = [tuple(row) for row in conn.execute('''
        SELECT repository_count, COUNT(*) AS unique_contents, SUM(occurrences) AS file_occurrences
        FROM reuse_groups GROUP BY repository_count ORDER BY repository_count''')]
    write_csv(output_dir / 'reuse_distribution.csv',
              ['distinct_repositories', 'unique_contents', 'file_occurrences'], hist_rows)
    write_csv(output_dir / 'top_reused.csv',
              ['file_sha', 'file_occurrences', 'distinct_repositories'],
              conn.execute('''SELECT file_sha, occurrences, repository_count FROM reuse_groups
                              ORDER BY repository_count DESC, file_sha ASC LIMIT 100'''))

    # Concentration metric: share of additional repo placements (beyond the first)
    # accounted for by the 1% most broadly distributed content hashes.
    top_k = max(1, math.ceil(total_groups * 0.01))
    top_extra = conn.execute('''
        SELECT COALESCE(SUM(repository_count-1),0) FROM (
            SELECT repository_count FROM reuse_groups
            ORDER BY repository_count DESC, file_sha ASC LIMIT ?
        )''', (top_k,)).fetchone()[0]
    summary = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'analysis_scope': 'Exact SKILL.md filenames (case-insensitive)' if only_skill_filename else 'All collected filename matches',
        'unique_content_hashes': total_groups,
        'file_occurrences': occurrences,
        'distinct_repo_content_placements': placements,
        'duplicate_file_occurrences': occurrences - total_groups,
        'duplicate_file_fraction': (occurrences - total_groups) / occurrences,
        'content_hashes_in_2plus_repositories': multiple_repo_groups,
        'fraction_contents_in_2plus_repositories': multiple_repo_groups / total_groups,
        'extra_repo_placements_beyond_first': extra_placements,
        'maximum_repositories_for_one_content_hash': max_repos,
        'top_1pct_hash_count': top_k,
        'top_1pct_share_of_extra_repo_placements': (top_extra / extra_placements if extra_placements else 0),
        'method': ('Group by git blob hash file_sha; for each group count distinct repo_full_name; '
                   'cross-repository reuse placements = max(distinct repositories - 1, 0).'),
        'limitations': ('This is a July 2026 snapshot. Identical hashes mean identical bytes; '
                        'different hashes do not establish independent origin. The top-1% measure '
                        'uses groups ranked by distinct repositories. Sample estimates cannot be '
                        'reported as full-dataset totals.'),
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    summary['plot_status'] = plot_distribution([(r[0], r[1]) for r in hist_rows],
                                                output_dir / 'reuse_distribution.png')
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description='GitSkills CS520 starter analysis')
    parser.add_argument('--db', type=Path, default=Path('data/raw/agent_skills_sample.db'),
                        help='Path to the supplied SQLite dataset; opened read-only')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('inspect', help='Print table names, columns, and row counts')
    sub.add_parser('validate', help='Check schema, hashes, representatives, and repo joins')
    rq1 = sub.add_parser('rq1', help='Run exact-hash cross-repository reuse concentration analysis')
    rq1.add_argument('--output-dir', type=Path, default=Path('outputs/sample'))
    rq1.add_argument('--only-skill-filename', action='store_true',
                     help='Sensitivity analysis: only include filenames equal to SKILL.md')
    args = parser.parse_args()
    try:
        with connect_database(args.db) as conn:
            if args.command == 'inspect':
                result = inspect(conn)
            elif args.command == 'validate':
                result = validate(conn)
            else:
                result = analyze_rq1(conn, args.output_dir, args.only_skill_filename)
            print(json.dumps(result, indent=2))
        return 0
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
