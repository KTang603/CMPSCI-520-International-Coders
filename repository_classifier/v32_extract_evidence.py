from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data" / "DuckDBAPI"))

from duckDBAPICode import open_source


def main():
    parser = argparse.ArgumentParser(
        description="Extract representative GitSkills evidence per repository."
    )
    parser.add_argument(
        "--output",
        default="RQ1/results/classification/v32/repository_evidence_v32_extracted.csv",
    )
    parser.add_argument("--max-skills", type=int, default=8)
    parser.add_argument("--excerpt-chars", type=int, default=1800)
    args = parser.parse_args()

    if args.max_skills < 1 or args.excerpt_chars < 100:
        parser.error("--max-skills must be positive and --excerpt-chars >= 100")

    output = (ROOT / args.output).resolve()
    if output.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)

    class SourceArgs:
        source = "full"
        parquet = None

    print("Connecting to the full GitSkills dataset...", flush=True)
    conn, description = open_source(SourceArgs())

    temp_dir = Path(r"C:\DuckDBTemp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_sql = str(temp_dir).replace("\\", "/").replace("'", "''")

    conn.execute("SET memory_limit = '6GB'")
    conn.execute("SET threads = 2")
    conn.execute("SET preserve_insertion_order = false")
    conn.execute(f"SET temp_directory = '{temp_sql}'")

    print("DuckDB settings: memory_limit=6GB, threads=2, "
          "preserve_insertion_order=false", flush=True)
    print("DuckDB temporary directory:", temp_dir, flush=True)

    try:
        print("Deduplicating and ranking skill documents...", flush=True)

        conn.execute("""
            CREATE TEMP TABLE ranked_skills AS
            WITH deduplicated AS (
                SELECT
                    repo_full_name,
                    path,
                    filename,
                    location_class,
                    file_sha,
                    name,
                    description,
                    content,
                    body_chars,
                    frontmatter_valid,
                    ROW_NUMBER() OVER (
                        PARTITION BY repo_full_name, file_sha
                        ORDER BY
                            CASE WHEN content IS NOT NULL
                                AND TRIM(content) <> '' THEN 1 ELSE 0 END DESC,
                            dedup_primary DESC,
                            frontmatter_valid DESC,
                            CASE WHEN description IS NOT NULL
                                AND TRIM(description) <> '' THEN 1 ELSE 0 END DESC,
                            CASE WHEN name IS NOT NULL
                                AND TRIM(name) <> '' THEN 1 ELSE 0 END DESC,
                            COALESCE(body_chars, 0) DESC,
                            CASE WHEN location_class = 'canonical'
                                THEN 1 ELSE 0 END DESC,
                            path
                    ) AS duplicate_rank
                FROM artifacts
                WHERE lower(filename) = 'skill.md'
                  AND file_sha IS NOT NULL
                  AND TRIM(file_sha) <> ''
            ),
            unique_skills AS (
                SELECT *
                FROM deduplicated
                WHERE duplicate_rank = 1
            )
            SELECT *,
                ROW_NUMBER() OVER (
                    PARTITION BY repo_full_name
                    ORDER BY
                        frontmatter_valid DESC,
                        CASE WHEN description IS NOT NULL
                            AND TRIM(description) <> '' THEN 1 ELSE 0 END DESC,
                        CASE WHEN name IS NOT NULL
                            AND TRIM(name) <> '' THEN 1 ELSE 0 END DESC,
                        COALESCE(body_chars, 0) DESC,
                        path
                ) AS skill_rank
            FROM unique_skills
        """)

        print("Aggregating repository-level evidence...", flush=True)

        conn.execute("""
            CREATE TEMP TABLE repository_evidence AS
            WITH all_repositories AS (
                SELECT DISTINCT repo_full_name
                FROM artifacts
            ),
            aggregated AS (
                SELECT
                    repo_full_name,
                    COUNT(*) AS unique_skill_count,
                    COUNT(*) FILTER (
                        WHERE name IS NOT NULL AND TRIM(name) <> ''
                    ) AS named_skill_count,
                    COUNT(*) FILTER (
                        WHERE description IS NOT NULL
                          AND TRIM(description) <> ''
                    ) AS described_skill_count,
                    COUNT(*) FILTER (
                        WHERE content IS NOT NULL AND TRIM(content) <> ''
                    ) AS content_skill_count,
                    COUNT(*) FILTER (
                        WHERE frontmatter_valid = 1
                    ) AS valid_frontmatter_count,
                    COUNT(*) FILTER (
                        WHERE skill_rank <= ?
                    ) AS selected_skill_count,
                    string_agg(
                        CONCAT(
                            'Skill name: ',
                            COALESCE(name, '[unavailable]'),
                            '\nDescription: ',
                            COALESCE(description, '[unavailable]'),
                            '\nLocation: ',
                            COALESCE(path, '[unavailable]'),
                            '\nContent excerpt:\n',
                            COALESCE(
                                LEFT(content, ?),
                                '[content unavailable]'
                            )
                        ),
                        '\n\n========== SKILL ==========\n'
                        ORDER BY skill_rank
                    ) FILTER (WHERE skill_rank <= ?) AS evidence_text
                FROM ranked_skills
                GROUP BY repo_full_name
            )
            SELECT
                r.repo_full_name,
                COALESCE(a.unique_skill_count, 0) AS unique_skill_count,
                COALESCE(a.named_skill_count, 0) AS named_skill_count,
                COALESCE(a.described_skill_count, 0) AS described_skill_count,
                COALESCE(a.content_skill_count, 0) AS content_skill_count,
                COALESCE(a.valid_frontmatter_count, 0)
                    AS valid_frontmatter_count,
                COALESCE(a.selected_skill_count, 0) AS selected_skill_count,
                COALESCE(a.evidence_text, '') AS evidence_text
            FROM all_repositories r
            LEFT JOIN aggregated a USING (repo_full_name)
        """, [args.max_skills, args.excerpt_chars, args.max_skills])

        print("Writing output CSV...", flush=True)
        output_sql = str(output).replace("\\", "/").replace("'", "''")
        conn.execute(f"""
            COPY (
                SELECT *
                FROM repository_evidence
                ORDER BY repo_full_name
            )
            TO '{output_sql}'
            (HEADER, DELIMITER ',', QUOTE '"', ESCAPE '"')
        """)

        summary = conn.execute("""
            SELECT
                COUNT(*) AS repositories,
                COUNT(*) FILTER (
                    WHERE selected_skill_count > 0
                ) AS repositories_with_evidence,
                COUNT(*) FILTER (
                    WHERE named_skill_count > 0
                ) AS repositories_with_names,
                COUNT(*) FILTER (
                    WHERE described_skill_count > 0
                ) AS repositories_with_descriptions,
                COUNT(*) FILTER (
                    WHERE content_skill_count > 0
                ) AS repositories_with_content,
                COUNT(*) FILTER (
                    WHERE selected_skill_count = 0
                ) AS repositories_without_evidence,
                SUM(unique_skill_count) AS unique_skill_documents
            FROM repository_evidence
        """).fetchone()

        labels = [
            "repositories",
            "repositories_with_evidence",
            "repositories_with_names",
            "repositories_with_descriptions",
            "repositories_with_content",
            "repositories_without_evidence",
            "unique_skill_documents",
        ]

        print("\nEXTRACTION SUMMARY")
        print("Source:", description)
        for label, value in zip(labels, summary):
            print(f"{label}: {value:,}")
        print("max_skills_per_repository:", args.max_skills)
        print("excerpt_chars_per_skill:", args.excerpt_chars)
        print("output:", output)

    finally:
        conn.close()


if __name__ == "__main__":
    main()
