#!/usr/bin/env python3
"""Prepare and evaluate repo-classifier predictions for GitSkills repositories.

The script fetches the repository list from the full GitSkills Hugging Face
dataset, matches it to the full metadata CSV, and classifies repositories whose
primary language is supported by repo-classifier (PHP, Python, JavaScript).
Human-reviewed labels are kept separate from predictions and are required for
accuracy metrics.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sqlite3
import sys
import time
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "RQ1" / "scripts"))

import gitskills_duckdb
from repo_classifier import (
    CLASSIFIERS,
    classify_repository_heuristic,
)

DEFAULT_METADATA = ROOT / "RQ1" / "results" / "full" / "repository_classification_inputs.csv"
DEFAULT_OUTPUT = ROOT / "RQ1" / "results" / "full" / "repo_classifier_validation"
REPOSITORY_FIELDS = ("repo_full_name", "language", "description")
SUPPORTED_CLASSIFIERS = {
    "php": CLASSIFIERS.php,
    "python": CLASSIFIERS.python,
    "javascript": CLASSIFIERS.javascript,
}


def read_metadata(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Repository metadata CSV not found: {path}. "
            "Generate the full-dataset repository_classification_inputs.csv first."
        )
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"repo_full_name", "language", "description"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "Metadata CSV must contain repo_full_name, language, and description columns."
            )
        metadata: Dict[str, Dict[str, str]] = {}
        for row in reader:
            name = (row.get("repo_full_name") or "").strip()
            if not name:
                continue
            current = metadata.get(name)
            if current is None:
                metadata[name] = {
                    "language": (row.get("language") or "").strip(),
                    "description": (row.get("description") or "").strip(),
                }
            else:
                for field in ("language", "description"):
                    if not current[field] and row.get(field):
                        current[field] = row[field].strip()
    return metadata


def fetch_huggingface_repositories() -> List[str]:
    args = argparse.Namespace(source="full", db=None, parquet=None)
    connection, _description = gitskills_duckdb.open_source(args)
    try:
        rows = connection.execute(
            """
            SELECT DISTINCT TRIM(repo_full_name)
            FROM artifacts
            WHERE repo_full_name IS NOT NULL AND TRIM(repo_full_name) <> ''
            ORDER BY 1
            """
        ).fetchall()
    finally:
        connection.close()
    return [row[0] for row in rows]


def write_repository_snapshot(
    path: Path,
    repository_names: Iterable[str],
    metadata: Dict[str, Dict[str, str]],
) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    metadata_by_casefold = {
        name.casefold(): details for name, details in metadata.items()
    }
    seen_names = set()
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=REPOSITORY_FIELDS)
        writer.writeheader()
        for name in repository_names:
            normalized_name = name.casefold()
            if normalized_name in seen_names:
                continue
            seen_names.add(normalized_name)
            details = metadata.get(name) or metadata_by_casefold.get(normalized_name, {})
            record = {
                "repo_full_name": name,
                "language": details.get("language", ""),
                "description": details.get("description", ""),
            }
            writer.writerow(record)
            records.append(record)
    return records


def read_repository_snapshot(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Repository snapshot not found: {path}. Run the 'prepare' command first."
        )
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def load_or_fetch_repositories(
    source: str,
    metadata_csv: Path,
    output_dir: Path,
    refresh: bool,
) -> List[Dict[str, str]]:
    snapshot = output_dir / "dataset_repositories.csv"
    manifest_path = output_dir / "dataset_repositories.source.json"
    metadata_stat = metadata_csv.stat() if metadata_csv.is_file() else None
    expected_manifest = {
        "source": source,
        "metadata_csv": str(metadata_csv.resolve()),
        "metadata_size": metadata_stat.st_size if metadata_stat else None,
        "metadata_modified_ns": metadata_stat.st_mtime_ns if metadata_stat else None,
    }
    if snapshot.is_file() and manifest_path.is_file() and not refresh:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest == expected_manifest:
            return read_repository_snapshot(snapshot)

    metadata = read_metadata(metadata_csv)
    if source == "huggingface":
        names = fetch_huggingface_repositories()
    else:
        names = sorted(metadata)
    records = write_repository_snapshot(snapshot, names, metadata)
    manifest_path.write_text(
        json.dumps(expected_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return records


def supported_language(language: str) -> Optional[str]:
    normalized = language.strip().casefold()
    return normalized if normalized in SUPPORTED_CLASSIFIERS else None


def create_annotation_sample(
    repositories: List[Dict[str, str]],
    output_path: Path,
    per_language: int,
    seed: int,
) -> int:
    if output_path.exists():
        return 0
    randomizer = random.Random(seed)
    by_language: Dict[str, List[Dict[str, str]]] = {
        language: [] for language in SUPPORTED_CLASSIFIERS
    }
    for repository in repositories:
        language = supported_language(repository.get("language", ""))
        if language:
            by_language[language].append(repository)

    fields = (
        "repo_full_name",
        "github_url",
        "language",
        "description",
        "allowed_categories",
        "reference_category",
        "annotator_notes",
    )
    count = 0
    with output_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        for language, candidates in by_language.items():
            candidates.sort(key=lambda item: item["repo_full_name"])
            selected = randomizer.sample(candidates, min(per_language, len(candidates)))
            category_list = "; ".join(SUPPORTED_CLASSIFIERS[language].type_names)
            for repository in selected:
                name = repository["repo_full_name"]
                writer.writerow(
                    {
                        "repo_full_name": name,
                        "github_url": f"https://github.com/{name}",
                        "language": repository.get("language", ""),
                        "description": repository.get("description", ""),
                        "allowed_categories": category_list,
                        "reference_category": "",
                        "annotator_notes": "",
                    }
                )
                count += 1
    return count


def connect_cache(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            repo_full_name TEXT PRIMARY KEY,
            language TEXT NOT NULL,
            status TEXT NOT NULL,
            predicted_category TEXT,
            top_score REAL,
            scores_json TEXT,
            error TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.commit()
    return connection


def classify_repositories(
    repositories: List[Dict[str, str]],
    connection: sqlite3.Connection,
    limit: Optional[int],
    retry_errors: bool,
    delay_seconds: float,
) -> Tuple[int, int]:
    candidates = [
        repository
        for repository in repositories
        if supported_language(repository.get("language", ""))
    ]
    if limit is not None:
        candidates = candidates[:limit]
    cached = {
        (name, language): status
        for name, language, status in connection.execute(
            "SELECT repo_full_name, language, status FROM predictions"
        )
    }
    pending = [
        repository
        for repository in candidates
        if (repository["repo_full_name"], repository.get("language", "")) not in cached
        or (
            retry_errors
            and cached.get((repository["repo_full_name"], repository.get("language", "")))
            == "error"
        )
    ]
    print(
        f"Supported repositories in this run: {len(candidates)}; "
        f"already completed: {len(candidates) - len(pending)}; "
        f"to classify: {len(pending)}.",
        flush=True,
    )
    success_count = error_count = 0
    for index, repository in enumerate(pending, start=1):
        name = repository["repo_full_name"]
        language = supported_language(repository.get("language", ""))
        if not language:
            continue
        if name.count("/") != 1 or any(not part for part in name.split("/")):
            status, predicted, top_score, scores_json, error = (
                "error",
                None,
                None,
                None,
                "Repository name must be in owner/repository format.",
            )
        else:
            try:
                scores = classify_repository_heuristic(
                    f"https://github.com/{name}",
                    SUPPORTED_CLASSIFIERS[language],
                )
                invalid_scores = [
                    category
                    for category, score in scores.items()
                    if category not in SUPPORTED_CLASSIFIERS[language].type_names
                    or not isinstance(score, (int, float))
                    or not math.isfinite(score)
                    or score < 0
                    or score > 1
                ]
                if invalid_scores:
                    raise ValueError(
                        f"Classifier returned invalid categories or scores: {invalid_scores}"
                    )
                if scores and max(scores.values()) > 0:
                    predicted = max(scores, key=scores.get)
                    top_score = float(scores[predicted])
                    status = "classified"
                else:
                    predicted = None
                    top_score = None
                    status = "unclassified"
                scores_json = json.dumps(scores, sort_keys=True)
                error = None
            except ValueError as exc:
                status, predicted, top_score, scores_json, error = (
                    "error",
                    None,
                    None,
                    None,
                    str(exc),
                )

        connection.execute(
            """
            INSERT INTO predictions
                (repo_full_name, language, status, predicted_category, top_score,
                 scores_json, error, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(repo_full_name) DO UPDATE SET
                language=excluded.language,
                status=excluded.status,
                predicted_category=excluded.predicted_category,
                top_score=excluded.top_score,
                scores_json=excluded.scores_json,
                error=excluded.error,
                updated_at=excluded.updated_at
            """,
            (
                name,
                repository.get("language", ""),
                status,
                predicted,
                top_score,
                scores_json,
                error,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        if status == "error":
            error_count += 1
        else:
            success_count += 1
        if index % 25 == 0:
            connection.commit()
            print(f"Processed {index}/{len(pending)} repositories.", flush=True)
        if delay_seconds:
            time.sleep(delay_seconds)
    connection.commit()
    failed_names = {
        row[0]
        for row in connection.execute(
            "SELECT repo_full_name FROM predictions WHERE status = 'error'"
        )
    }
    error_count = sum(
        repository["repo_full_name"] in failed_names for repository in candidates
    )
    return success_count, error_count


def export_predictions(connection: sqlite3.Connection, output_dir: Path) -> None:
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(
            [
                "repo_full_name",
                "language",
                "status",
                "predicted_category",
                "top_score",
                "scores_json",
                "error",
            ]
        )
        writer.writerows(
            connection.execute(
                """
                SELECT repo_full_name, language, status, predicted_category,
                       top_score, scores_json, error
                FROM predictions ORDER BY repo_full_name
                """
            )
        )


def classification_summary(
    connection: sqlite3.Connection,
    repositories: List[Dict[str, str]],
    source: str,
    output_dir: Path,
) -> Dict[str, object]:
    counts = {
        status: count
        for status, count in connection.execute(
            "SELECT status, COUNT(*) FROM predictions GROUP BY status"
        )
    }
    language_counts: Dict[str, int] = {}
    supported_count = 0
    for repository in repositories:
        language = repository.get("language", "").strip() or "(missing)"
        language_counts[language] = language_counts.get(language, 0) + 1
        if supported_language(language):
            supported_count += 1
    result: Dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_source": source,
        "dataset_repository_count": len(repositories),
        "classifier_supported_languages": list(SUPPORTED_CLASSIFIERS),
        "supported_repository_count": supported_count,
        "unsupported_or_missing_language_count": len(repositories) - supported_count,
        "repository_counts_by_language": dict(sorted(language_counts.items())),
        "prediction_status_counts": counts,
        "reference_labels": "Human labels are required; predictions are not ground truth.",
        "outputs": {
            "predictions": str(output_dir / "predictions.csv"),
            "annotation_sample": str(output_dir / "annotation_sample.csv"),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def compute_metrics(
    labeled_predictions: List[Tuple[str, str, str]],
) -> Dict[str, object]:
    labels = sorted(
        {
            (language, category)
            for truth, predicted, language in labeled_predictions
            for category in (truth, predicted)
        }
    )
    confusion: Dict[Tuple[str, str, str], int] = {}
    for truth, predicted, language in labeled_predictions:
        key = (language, truth, predicted)
        confusion[key] = confusion.get(key, 0) + 1

    per_class: Dict[str, Dict[str, float]] = {}
    multiple_languages = len({language for language, _category in labels}) > 1
    for language, category in labels:
        true_positive = confusion.get((language, category, category), 0)
        false_positive = sum(
            confusion.get((language, truth, category), 0)
            for label_language, truth in labels
            if label_language == language and truth != category
        )
        false_negative = sum(
            confusion.get((language, category, predicted), 0)
            for label_language, predicted in labels
            if label_language == language
            if predicted != category
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        label = f"{language}:{category}" if multiple_languages else category
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(
                confusion.get((language, category, predicted), 0)
                for label_language, predicted in labels
                if label_language == language
            ),
        }
    count = len(labeled_predictions)
    return {
        "evaluated_count": count,
        "accuracy": (
            sum(truth == predicted for truth, predicted, _language in labeled_predictions)
            / count
            if count
            else None
        ),
        "macro_f1": (
            sum(metrics["f1"] for metrics in per_class.values()) / len(per_class)
            if per_class
            else None
        ),
        "per_class": per_class,
    }


def evaluate_labels(
    labels_path: Path,
    connection: sqlite3.Connection,
    output_dir: Path,
) -> Dict[str, object]:
    if not labels_path.is_file():
        raise FileNotFoundError(f"Reference-label CSV not found: {labels_path}")
    predictions: Dict[str, Tuple[str, str, Optional[str]]] = {}
    for name, language, status, category in connection.execute(
        """
        SELECT repo_full_name, language, status, predicted_category
        FROM predictions ORDER BY updated_at
        """
    ):
        predictions[name] = (language, status, category)
    by_language: Dict[str, List[Tuple[str, str, str]]] = {}
    skipped_uncertain = missing_predictions = 0
    seen_labels: Dict[str, str] = {}
    with labels_path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"repo_full_name", "reference_category"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "Labels CSV must contain repo_full_name and reference_category columns."
            )
        for row in reader:
            name = (row.get("repo_full_name") or "").strip()
            truth = (row.get("reference_category") or "").strip()
            if not name or not truth:
                continue
            if truth.casefold() in {"unknown", "uncertain", "unknown/uncertain"}:
                skipped_uncertain += 1
                continue
            previous = seen_labels.get(name)
            if previous is not None:
                if previous.casefold() != truth.casefold():
                    raise ValueError(f"Conflicting reference labels for repository: {name}")
                continue
            seen_labels[name] = truth
            prediction = predictions.get(name)
            if prediction is None or prediction[1] == "error":
                missing_predictions += 1
                continue
            language, status, predicted = prediction
            if status == "unclassified":
                predicted = "__UNCLASSIFIED__"
            if not predicted:
                missing_predictions += 1
                continue
            classifier_name = supported_language(language)
            if classifier_name is None:
                missing_predictions += 1
                continue
            allowed = {
                category.casefold(): category
                for category in SUPPORTED_CLASSIFIERS[classifier_name].type_names
            }
            if truth.casefold() not in allowed:
                raise ValueError(
                    f"Invalid reference category {truth!r} for {name}; "
                    f"allowed: {', '.join(SUPPORTED_CLASSIFIERS[classifier_name].type_names)}"
                )
            by_language.setdefault(classifier_name, []).append(
                (allowed[truth.casefold()], predicted, classifier_name)
            )

    language_metrics = {
        language: compute_metrics(records) for language, records in sorted(by_language.items())
    }
    all_records = [record for records in by_language.values() for record in records]
    result: Dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "labels_file": str(labels_path),
        "overall": compute_metrics(all_records),
        "by_language": language_metrics,
        "excluded_uncertain_labels": skipped_uncertain,
        "labeled_repositories_without_predictions": missing_predictions,
        "note": (
            "Metrics use only independently labeled repositories with a prediction. "
            "The annotation sample is balanced by language, so overall metrics are "
            "not population-weighted; use by_language for language-specific results."
        ),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as destination:
        writer = csv.writer(destination)
        writer.writerow(["language", "reference_category", "predicted_category", "count"])
        for language, records in sorted(by_language.items()):
            counts: Dict[Tuple[str, str], int] = {}
            for truth, predicted, _ in records:
                counts[(truth, predicted)] = counts.get((truth, predicted), 0) + 1
            for (truth, predicted), count in sorted(counts.items()):
                writer.writerow([language, truth, predicted, count])
    return result


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source",
        choices=("huggingface", "csv"),
        default="huggingface",
        help="Fetch repository names from Hugging Face, or use names in the metadata CSV.",
    )
    parser.add_argument("--metadata-csv", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--refresh-source",
        action="store_true",
        help="Fetch repository names again instead of reusing dataset_repositories.csv.",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare", help="Fetch repository names and create a blind annotation sample."
    )
    add_common_arguments(prepare)
    prepare.add_argument("--sample-per-language", type=int, default=100)
    prepare.add_argument("--seed", type=int, default=520)

    classify = commands.add_parser(
        "classify", help="Run the heuristic classifier and save resumable predictions."
    )
    add_common_arguments(classify)
    classify.add_argument("--limit", type=int, help="Classify only the first N supported repos.")
    classify.add_argument(
        "--confirm-full-run",
        action="store_true",
        help="Required for an unlimited run, which fetches READMEs from GitHub.",
    )
    classify.add_argument("--retry-errors", action="store_true")
    classify.add_argument("--delay-seconds", type=float, default=0.1)

    evaluate = commands.add_parser(
        "evaluate", help="Compare predictions with manually reviewed reference labels."
    )
    evaluate.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    evaluate.add_argument(
        "--labels",
        type=Path,
        help="Completed annotation CSV (defaults to output-dir/annotation_sample.csv).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        if args.command == "prepare":
            if args.sample_per_language < 1:
                raise ValueError("--sample-per-language must be at least 1.")
            repositories = load_or_fetch_repositories(
                args.source, args.metadata_csv, args.output_dir, args.refresh_source
            )
            created = create_annotation_sample(
                repositories,
                args.output_dir / "annotation_sample.csv",
                args.sample_per_language,
                args.seed,
            )
            print(
                f"Prepared {len(repositories)} dataset repositories. "
                f"Created {created} annotation rows "
                f"({args.output_dir / 'annotation_sample.csv'})."
            )
            return 0

        if args.command == "classify":
            if args.limit is not None and args.limit < 1:
                raise ValueError("--limit must be at least 1.")
            if not math.isfinite(args.delay_seconds) or args.delay_seconds < 0:
                raise ValueError("--delay-seconds must be a finite, non-negative number.")
            if args.limit is None and not args.confirm_full_run:
                raise ValueError(
                    "An unlimited classification run makes many GitHub README requests. "
                    "Pass --limit N for a bounded run, or --confirm-full-run to proceed."
                )
            repositories = load_or_fetch_repositories(
                args.source, args.metadata_csv, args.output_dir, args.refresh_source
            )
            create_annotation_sample(
                repositories, args.output_dir / "annotation_sample.csv", 100, 520
            )
            cache = connect_cache(args.output_dir / "predictions.sqlite3")
            try:
                successes, errors = classify_repositories(
                    repositories,
                    cache,
                    args.limit,
                    args.retry_errors,
                    args.delay_seconds,
                )
                export_predictions(cache, args.output_dir)
                summary = classification_summary(
                    cache, repositories, args.source, args.output_dir
                )
            finally:
                cache.close()
            print(json.dumps(summary, indent=2))
            print(f"Newly classified/unclassified: {successes}; errors: {errors}.")
            return 0 if errors == 0 else 1

        labels_path = args.labels or args.output_dir / "annotation_sample.csv"
        cache = connect_cache(args.output_dir / "predictions.sqlite3")
        try:
            result = evaluate_labels(labels_path, cache, args.output_dir)
        finally:
            cache.close()
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
