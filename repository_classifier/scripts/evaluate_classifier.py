#!/usr/bin/env python3
"""Reproduce the original adjudicated classifier evaluation."""
import argparse
import json
from pathlib import Path

import pandas as pd

from classify import TAXONOMY

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "results/classifier_predictions.csv"
ANNOTATIONS = ROOT / "data/human_annotation_master.csv"
ADJUDICATION = ROOT / "data/adjudication_overrides.csv"
REFERENCE = ROOT / "evaluation/reference"
CATEGORIES = sorted(TAXONOMY)
PURPOSES = [category for category in TAXONOMY if category != "unknown"]


def read_labels(path, label_col):
    labels = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    names = labels["repo_full_name"]
    if names.str.strip().ne(names).any() or names.eq("").any() or names.str.lower().duplicated().any():
        raise ValueError(f"Invalid or duplicate repository identifier in {path}")
    if not labels[label_col].isin(TAXONOMY).all():
        raise ValueError(f"Invalid {label_col} in {path}")
    return labels


def apply_adjudication(reference, overrides):
    """Replay the seven original reviewed records as a sparse overlay."""
    base = reference.set_index("repo_full_name", drop=False)
    changes = overrides.set_index("repo_full_name")
    if not changes.index.isin(base.index).all():
        raise ValueError("Adjudication records do not match the supplied reference sample")
    if not base.loc[changes.index, "human_label"].eq(changes.original_human_label).all():
        raise ValueError("Adjudication records do not match the original labels")
    columns = ["human_label", "confidence", "annotation_status", "evidence_sufficient", "evidence", "notes"]
    base.loc[changes.index, columns] = changes[columns]
    return base.reset_index(drop=True)


def confusion(labels):
    return pd.crosstab(labels.human_label, labels.primary_category).reindex(
        index=CATEGORIES, columns=CATEGORIES, fill_value=0
    )


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def score_categories(matrix, include_abstentions):
    scores = []
    for category in PURPOSES:
        tp = int(matrix.at[category, category])
        predicted = int(matrix.loc[PURPOSES, category].sum())
        support = int(matrix.loc[category, PURPOSES].sum())
        if include_abstentions:
            support += int(matrix.at[category, "unknown"])
        scores.append({
            "category": category,
            "human_support": support,
            "classifier_prediction_count": predicted,
            "precision": ratio(tp, predicted),
            "recall": ratio(tp, support),
            "f1": ratio(2 * tp, predicted + support),
        })
    return pd.DataFrame(scores)


def evaluate(matched, scope):
    evaluable = matched[matched.human_label.ne("unknown")]
    usable = evaluable.primary_category.ne("unknown")
    correct = int((usable & evaluable.primary_category.eq(evaluable.human_label)).sum())
    n = len(evaluable)
    usable_count = int(usable.sum())
    if not n:
        raise ValueError("No adjudicable reference records")
    matrix = confusion(evaluable)
    selective = score_categories(matrix, include_abstentions=False)
    end_to_end = score_categories(matrix, include_abstentions=True)
    summary = {
        "scope": scope,
        "repositories_in_sample": len(matched),
        "human_adjudicable_repositories": n,
        "human_unknown_excluded": len(matched) - n,
        "usable_classifier_predictions_on_adjudicable_repositories": usable_count,
        "correct_usable_predictions": correct,
        "incorrect_usable_predictions": usable_count - correct,
        "classifier_abstentions_on_adjudicable_repositories": n - usable_count,
        "selective_accuracy": ratio(correct, usable_count),
        "evaluation_coverage": usable_count / n,
        "end_to_end_exact_match_yield": correct / n,
        "macro_precision_14_classes": float(selective.precision.mean()),
        "macro_recall_14_classes": float(selective.recall.mean()),
        "macro_f1_14_classes": float(selective.f1.mean()),
        "weighted_f1_14_classes": ratio(float((selective.f1 * selective.human_support).sum()), usable_count),
        "unknown_classifier_outputs_all_1100": int(matched.primary_category.eq("unknown").sum()),
        "classifier_category_output_rate_all_1100": float(matched.primary_category.ne("unknown").mean()),
    }
    return summary, matrix, selective, end_to_end


def comparison_table(original, adjudicated):
    fields = {
        "human_adjudicable_repositories": "human_adjudicable_repositories",
        "usable_predictions": "usable_classifier_predictions_on_adjudicable_repositories",
        "correct": "correct_usable_predictions",
        "selective_accuracy": "selective_accuracy",
        "evaluation_coverage": "evaluation_coverage",
        "end_to_end_exact_match_yield": "end_to_end_exact_match_yield",
        "macro_precision": "macro_precision_14_classes",
        "macro_recall": "macro_recall_14_classes",
        "macro_f1": "macro_f1_14_classes",
        "weighted_f1": "weighted_f1_14_classes",
    }
    return pd.DataFrame([
        {"annotation_version": label, **{field: summary[key] for field, key in fields.items()}}
        for label, summary in [("Original annotations", original), ("Adjudicated annotations", adjudicated)]
    ])


def verify(summary, matrix, selective, supplied_labels):
    if supplied_labels:
        expected = pd.read_csv(REFERENCE / "confusion_matrix_1100_supplied_labels.csv", index_col=0)
        pd.testing.assert_frame_equal(matrix, expected, check_names=False)
        return
    expected = json.loads((REFERENCE / "final_metrics.json").read_text())
    for key, value in expected.items():
        if key != "evaluation_basis" and abs(summary[key] - value) > 1e-12:
            raise ValueError(f"Official evaluation metric mismatch: {key}")
    rows = pd.read_csv(REFERENCE / "final_per_category_metrics.csv").set_index("category").sort_index()
    pd.testing.assert_frame_equal(selective.set_index("category").sort_index(), rows,
                                  rtol=1e-12, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supplied-labels", action="store_true",
                        help="Use original reference labels before adjudication")
    args = parser.parse_args()
    predictions = read_labels(args.predictions, "primary_category")
    original = read_labels(ANNOTATIONS, "human_label")
    reference = original
    exclusions = []
    if args.supplied_labels:
        scope = f"All {len(reference):,} supplied reference records before adjudication"
    else:
        overrides = read_labels(ADJUDICATION, "human_label")
        reference = apply_adjudication(reference, overrides)
        exclusions = overrides.loc[overrides.human_label.eq("unknown"),
                                  ["repo_full_name", "decision_basis"]].to_dict("records")
        scope = f"{int(reference.human_label.ne('unknown').sum()):,} adjudicable reference records"

    if set(predictions.repo_full_name) != set(reference.repo_full_name):
        raise ValueError("Prediction and reference repository IDs differ")
    keys = ["repo_full_name", "primary_category", "processing_status", "method"]
    joined = predictions[keys].merge(
        reference[["repo_full_name", "human_label", "evidence_sufficient"]],
        on="repo_full_name", validate="one_to_one",
    )
    summary, matrix, selective, end_to_end = evaluate(joined, scope)
    comparison = None
    if not args.supplied_labels:
        prior_join = joined.drop(columns="human_label").merge(
            original[["repo_full_name", "human_label"]], on="repo_full_name", validate="one_to_one"
        )
        previous, _, _, _ = evaluate(prior_join, "Supplied labels before adjudication")
        comparison = comparison_table(previous, summary)
    summary["exclusions"] = exclusions
    summary["prediction_provenance"] = {}
    for column in ("metadata_level", "method", "processing_status", "classifier_version", "taxonomy_version"):
        if column in predictions:
            summary["prediction_provenance"][column] = {
                key: int(count) for key, count in predictions[column].value_counts().items()
            }
    if args.predictions.resolve() == PREDICTIONS:
        verify(summary, matrix, selective, args.supplied_labels)
        if comparison is not None:
            expected = pd.read_csv(REFERENCE / "original_vs_adjudicated_metrics.csv")
            pd.testing.assert_frame_equal(comparison, expected, rtol=1e-12, atol=1e-12)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    matrix.to_csv(args.output / "confusion_matrix.csv")
    selective.to_csv(args.output / "per_category_metrics.csv", index=False)
    end_to_end.to_csv(args.output / "per_category_end_to_end.csv", index=False)
    joined.to_csv(args.output / "matched_labels.csv", index=False)
    abstentions = joined[joined.human_label.ne("unknown") & joined.primary_category.eq("unknown")]
    abstentions.to_csv(args.output / "adjudicable_abstentions.csv", index=False)
    if comparison is not None:
        comparison.to_csv(args.output / "original_vs_adjudicated_metrics.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
