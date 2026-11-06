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

try:
    import duckdb
except ImportError:
    sys.exit('DuckDB is required. Run: python3 -m pip install "duckdb>=1.4,<1.5"')

DATASET_ID = 'mvaccargiu/gitskills'
HF_ARTIFACTS_DIR = 'data/artifacts'
HF_API = f'https://huggingface.co/api/datasets/{DATASET_ID}/tree/main/{HF_ARTIFACTS_DIR}?recursive=true'
REQUIRED_COLUMNS = {'repo_full_name', 'file_sha', 'filename', 'dedup_primary'}


def sql_string(value: str) -> str:
    """Quote a controlled file path as a DuckDB SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def load_extension(conn: duckdb.DuckDBPyConnection, extension: str) -> None:
    """Load an existing extension, installing it when necessary."""
    try:
        conn.execute(f'LOAD {extension}')
    except duckdb.Error:
        try:
            conn.execute(f'INSTALL {extension}')
            conn.execute(f'LOAD {extension}')
        except duckdb.Error as exc:
            raise RuntimeError(
                f'Cannot load DuckDB extension {extension!r}. '
                'Check your internet connection and DuckDB installation.'
            ) from exc


def list_remote_parquets() -> list[str]:
    """List published Parquet shards using the Hugging Face public API.

    Discovering filenames avoids assuming particular shard names or glob support.
    """
    next_url = HF_API
    urls: set[str] = set()
    seen_pages: set[str] = set()
    while next_url:
        if next_url in seen_pages:
            raise RuntimeError('Hugging Face pagination repeated a page.')
        seen_pages.add(next_url)
        req = Request(next_url, headers={'User-Agent': 'CS520-GitSkills-RQ1/1.0'})
        try:
            with urlopen(req, timeout=40) as response:
                payload = json.load(response)
                link = response.headers.get('Link', '')
        except (OSError, URLError, ValueError) as exc:
            raise RuntimeError(f'Cannot list Hugging Face artifacts: {exc}') from exc
        if not isinstance(payload, list):
            raise RuntimeError('Unexpected Hugging Face API response; expected a file list.')
        for item in payload:
            if not isinstance(item, dict):
                continue
            path = item.get('path', '')
            if not isinstance(path, str) or not path.endswith('.parquet'):
                continue
            if item.get('type') not in (None, 'file'):
                continue
            if not path.startswith(HF_ARTIFACTS_DIR + '/'):
                continue
            urls.add(f'hf://datasets/{DATASET_ID}/{path}')
        match = re.search(r'<([^>]+)>;\s*rel="?next"?', link)
        next_url = match.group(1) if match else None
        if next_url and len(seen_pages) >= 100:
            raise RuntimeError('Hugging Face listing exceeded 100 pages; review pagination.')
    if not urls:
        raise RuntimeError('No artifact Parquet files found on Hugging Face.')
    return sorted(urls)


def open_source(args: argparse.Namespace) -> tuple[duckdb.DuckDBPyConnection, str]:
    """Return an isolated DuckDB connection with an `artifacts` view."""
    conn = duckdb.connect(':memory:')
    try:
        if args.source == 'sample':
            db_path = args.db.expanduser().resolve()
            if not db_path.is_file() or not db_path.stat().st_size:
                raise FileNotFoundError(f'Sample database missing or empty: {db_path}')
            load_extension(conn, 'sqlite')
            conn.execute(
                f'ATTACH {sql_string(str(db_path))} AS sample_db (TYPE SQLITE, READ_ONLY)'
            )
            conn.execute('CREATE TEMP VIEW artifacts AS SELECT * FROM sample_db.artifacts')
            source_description = str(db_path)
        else:
            load_extension(conn, 'httpfs') if args.source == 'full' or str(args.parquet).startswith(('https://', 'http://', 'hf://')) else None
            if args.source == 'full':
                files = list_remote_parquets()
                source_description = f'Hugging Face {DATASET_ID}, {len(files)} artifact Parquet shards'
                print(f'Found {len(files)} remote Parquet shards.', file=sys.stderr)
            else:
                if not args.parquet:
                    raise ValueError('--parquet PATH_OR_GLOB is required with --source parquet')
                files = [args.parquet]
                source_description = args.parquet
            source_sql = '[' + ', '.join(sql_string(f) for f in files) + ']'
            conn.execute(f'CREATE TEMP VIEW artifacts AS SELECT * FROM read_parquet({source_sql})')
        check_schema(conn)
        return conn, source_description
    except Exception:
        conn.close()
        raise


def check_schema(conn: duckdb.DuckDBPyConnection) -> list[str]:
    columns = [row[0] for row in conn.execute('DESCRIBE artifacts').fetchall()]
    missing = REQUIRED_COLUMNS - set(columns)
    if missing:
        raise ValueError(f'artifacts missing columns: {sorted(missing)}')
    return columns


def inspect(conn: duckdb.DuckDBPyConnection) -> dict:
    """Inspect the artifacts relation without materializing full file contents."""
    cols = check_schema(conn)
    return {
        'artifacts_columns': cols,
        'file_occurrences': conn.execute('SELECT COUNT(*) FROM artifacts').fetchone()[0],
        'distinct_content_hashes': conn.execute(
            'SELECT COUNT(DISTINCT file_sha) FROM artifacts'
        ).fetchone()[0],
        'note': 'File occurrences differ from unique content hashes and repository placements.',
    }


def validate(conn: duckdb.DuckDBPyConnection) -> dict:
    """Check columns, file hashes and one representative per unique hash."""
    check_schema(conn)
    row = conn.execute('''
        SELECT COUNT(*) AS n, COUNT(DISTINCT file_sha) AS h,
               COUNT(*) FILTER (WHERE dedup_primary = 1) AS representatives,
               COUNT(DISTINCT repo_full_name) AS repositories,
               COUNT(*) FILTER (WHERE file_sha IS NULL OR TRIM(file_sha) = '') AS empty_hashes
        FROM artifacts
    ''').fetchone()
    n, hashes, reps, repos, empties = row
    warnings = []
    if empties:
        warnings.append('Some rows have missing content hashes; RQ1 excludes them.')
    if reps != hashes:
        warnings.append('Representative count differs from distinct content hashes.')
    return {
        'file_occurrences': n,
        'distinct_content_hashes': hashes,
        'representative_rows': reps,
        'repositories_with_artifacts': repos,
        'empty_hashes': empties,
        'representative_invariant_holds': reps == hashes,
        'warnings': warnings,
    }


def plot_distribution(histogram: list[tuple[int, int]], output_path: Path) -> str:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return 'Plot skipped (optional matplotlib is not installed).'
    points = [(x, y) for x, y in histogram if x > 0 and y > 0]
    if not points:
        return 'Plot skipped (no data).'
    x, y = zip(*points)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, s=23, alpha=.8)
    ax.set(xscale='log', yscale='log',
           xlabel='Distinct repositories per content hash (log scale)',
           ylabel='Number of unique content hashes (log scale)',
           title='GitSkills — RQ1 Reuse Distribution')
    ax.grid(True, alpha=.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return f'Created {output_path.name}'


def export_csv(conn: duckdb.DuckDBPyConnection, query: str, destination: Path) -> None:
    """Stream SQL query results to CSV without collecting millions of rows in Python."""
    conn.execute(f"COPY ({query}) TO {sql_string(str(destination.resolve()))} (HEADER, DELIMITER ',')")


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



def create_run_dir() -> Path:
    """Create a unique, date-organized directory for one command execution."""
    now = datetime.now()
    run_dir = (
        Path('RQ1/results/runs')
        / now.strftime('%Y-%m-%d')
        / now.strftime('%H-%M-%S-%f')
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_json(output: dict, destination: Path) -> None:
    """Save a small command result as formatted JSON."""
    destination.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')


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
                     help='Output directory override (default: automatic date/time-stamped run folder)')
    rq1.add_argument('--only-skill-filename', action='store_true',
                     help='Case-insensitive exact SKILL.md filename filter')
    args = parser.parse_args()
    try:
        conn, description = open_source(args)
        try:
            # Each execution gets its own date/time-stamped output directory.
            # For rq1, an explicitly supplied --output-dir remains an override.
            run_dir = (
                args.output_dir if args.command == 'rq1' and args.output_dir
                else create_run_dir()
            )

            if args.command == 'inspect':
                output = inspect(conn)
                save_json(output, run_dir / 'inspect.json')
                saved_to = run_dir
            elif args.command == 'validate':
                output = validate(conn)
                save_json(output, run_dir / 'validate.json')
                saved_to = run_dir
            else:
                output_dir = args.output_dir or run_dir
                output = analyze_rq1(conn, output_dir, args.only_skill_filename,
                                     args.source, description)
                saved_to = output_dir

            print(json.dumps(output, indent=2))
            print(f'\nSaved outputs to: {saved_to.resolve()}', file=sys.stderr)
        finally:
            conn.close()
        return 0
    except (OSError, ValueError, RuntimeError, duckdb.Error) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())