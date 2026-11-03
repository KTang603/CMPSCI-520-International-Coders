#!/usr/bin/env python3
"""GitSkills RQ1 reuse concentration analysis, powered by DuckDB.

Supports the existing local SQLite sample (via DuckDB's sqlite extension) and
remote full GitSkills Parquet files on Hugging Face (via DuckDB's httpfs).
All aggregation is performed in DuckDB; Python only handles small summaries
and the histogram used by the optional plot.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from pathlib import Path

import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2] / "data" / "DuckDBAPI"),
)

try:
    import duckdb
except ImportError:
    sys.exit('DuckDB is required. Run: python3 -m pip install "duckdb>=1.4,<1.5"')

from duckDBAPICode import (
    check_schema,
    export_csv,
    inspect,
    open_source,
    plot_distribution,
    validate,
)

DATASET_ID = 'mvaccargiu/gitskills'
HF_ARTIFACTS_DIR = 'data/artifacts'
HF_API = f'https://huggingface.co/api/datasets/{DATASET_ID}/tree/main/{HF_ARTIFACTS_DIR}?recursive=true'
REQUIRED_COLUMNS = {'repo_full_name', 'file_sha', 'filename', 'dedup_primary'}

def analyze_rq1(conn: duckdb.DuckDBPyConnection, output_dir: Path,
                only_skill_filename: bool = False, source: str = 'sample',
                source_description: str = '') -> dict:
    """Compute the original RQ1 metrics using one DuckDB aggregation.

    COUNT(DISTINCT repo_full_name) prevents two copies of the same skill in the
    same repository from being counted as separate reuse destinations.
    """
    check_schema(conn)
    output_dir.mkdir(parents=True, exist_ok=True)
    predicate = "file_sha IS NOT NULL AND TRIM(file_sha) <> ''"
    if only_skill_filename:
        predicate += " AND lower(filename) = 'skill.md'"

    # The remote Parquet files are scanned only to build this temporary aggregate.
    conn.execute('DROP TABLE IF EXISTS reuse_groups')
    conn.execute(f'''
        CREATE TEMP TABLE reuse_groups AS
        SELECT file_sha, COUNT(*) AS occurrences,
               COUNT(DISTINCT repo_full_name) AS repository_count
        FROM artifacts
        WHERE {predicate}
        GROUP BY file_sha
    ''')

    total, occurrences, placements, extra, multi, max_repos = conn.execute('''
        SELECT COUNT(*), COALESCE(SUM(occurrences), 0),
               COALESCE(SUM(repository_count), 0),
               COALESCE(SUM(repository_count - 1), 0),
               COALESCE(SUM(CASE WHEN repository_count >= 2 THEN 1 ELSE 0 END), 0),
               COALESCE(MAX(repository_count), 0)
        FROM reuse_groups
    ''').fetchone()
    if not total:
        raise ValueError('No valid hashes found. No outputs were produced.')

    export_csv(conn, '''
        SELECT file_sha, occurrences AS file_occurrences,
               repository_count AS distinct_repositories
        FROM reuse_groups ORDER BY file_sha
    ''', output_dir / 'reuse_by_content.csv')
    export_csv(conn, '''
        SELECT repository_count AS distinct_repositories,
               COUNT(*) AS unique_contents,
               SUM(occurrences) AS file_occurrences
        FROM reuse_groups GROUP BY repository_count ORDER BY repository_count
    ''', output_dir / 'reuse_distribution.csv')
    export_csv(conn, '''
        SELECT file_sha, occurrences AS file_occurrences,
               repository_count AS distinct_repositories
        FROM reuse_groups ORDER BY repository_count DESC, file_sha ASC LIMIT 100
    ''', output_dir / 'top_reused.csv')

    top_k = max(1, math.ceil(total * .01))
    top_extra = conn.execute('''
        SELECT COALESCE(SUM(repository_count - 1), 0)
        FROM (SELECT repository_count FROM reuse_groups
              ORDER BY repository_count DESC, file_sha ASC LIMIT ?)
    ''', [top_k]).fetchone()[0]
    histogram = conn.execute('''
        SELECT repository_count, COUNT(*)
        FROM reuse_groups GROUP BY repository_count ORDER BY repository_count
    ''').fetchall()
    summary = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'source': source,
        'source_details': source_description,
        'analysis_scope': ('Exact SKILL.md filenames (case-insensitive)' if only_skill_filename
                           else 'All collected filename matches'),
        'unique_content_hashes': total,
        'file_occurrences': occurrences,
        'distinct_repo_content_placements': placements,
        'duplicate_file_occurrences': occurrences - total,
        'duplicate_file_fraction': (occurrences - total) / occurrences,
        'content_hashes_in_2plus_repositories': multi,
        'fraction_contents_in_2plus_repositories': multi / total,
        'extra_repo_placements_beyond_first': extra,
        'maximum_repositories_for_one_content_hash': max_repos,
        'top_1pct_hash_count': top_k,
        'top_1pct_share_of_extra_repo_placements': top_extra / extra if extra else 0,
        'method': ('Exact file_sha grouping, COUNT(DISTINCT repo_full_name) per hash; '
                   'additional cross-repository placements = max(repositories - 1, 0).'),
        'limitations': ('Snapshot-based exact-byte reuse only; identical hashes do not establish '
                        'copying direction, and different hashes may share an origin. '
                        + ('These are sample estimates, not full-dataset totals.' if source == 'sample'
                           else 'These are results for the selected data source.')),
    }
    summary['plot_status'] = plot_distribution(histogram, output_dir / 'reuse_distribution.png')
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf-8'
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description='GitSkills RQ1 via DuckDB (local sample or remote full dataset)')
    parser.add_argument('--source', choices=['sample', 'full', 'parquet'], default='sample',
                        help='sample=local SQLite; full=remote Hugging Face; parquet=custom Parquet')
    parser.add_argument('--db', type=Path, default=Path('data/raw/agent_skills_sample.db'),
                        help='Local sample SQLite database; used with --source sample')
    parser.add_argument('--parquet', type=str,
                        help='Local/remote Parquet file or glob; used with --source parquet')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('inspect')
    sub.add_parser('validate')
    rq1 = sub.add_parser('rq1')
    rq1.add_argument('--output-dir', type=Path,
                     help='Output directory (defaults to RQ1/results/<source>)')
    rq1.add_argument('--only-skill-filename', action='store_true',
                     help='Case-insensitive exact SKILL.md filename filter')
    args = parser.parse_args()
    try:
        conn, description = open_source(args)
        try:
            if args.command == 'inspect':
                output = inspect(conn)
            elif args.command == 'validate':
                output = validate(conn)
            else:
                output_dir = args.output_dir or Path('RQ1/results') / args.source
                output = analyze_rq1(conn, output_dir, args.only_skill_filename,
                                     args.source, description)
            print(json.dumps(output, indent=2))
        finally:
            conn.close()
        return 0
    except (OSError, ValueError, RuntimeError, duckdb.Error) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
