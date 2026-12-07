#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

LABELS = [
    "application", "library_framework", "developer_tool",
    "infrastructure_config", "documentation", "education_tutorial",
    "research", "dataset", "template_scaffold", "catalog_collection",
    "agent_skill_collection", "plugin_extension", "personal_portfolio", "other",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--outdir", default="final_classifier_evaluation")
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(args.predictions)
    human = pd.read_csv(args.annotations)
    for name, df in [("predictions", pred), ("annotations", human)]:
        if df.repo_full_name.duplicated().any():
            raise ValueError(f"Duplicate repo_full_name in {name}")
    m = human[["repo_full_name", "human_label"]].merge(
        pred[["repo_full_name", "primary_category", "method", "processing_status"]],
        on="repo_full_name", how="outer", indicator=True, validate="one_to_one")
    if not (m._merge == "both").all():
        raise ValueError("Repository sets do not match exactly")
    m = m.drop(columns="_merge")
    evaluable = m[m.human_label.isin(LABELS)].copy()
    usable = evaluable[evaluable.primary_category.isin(LABELS)].copy()
    abstain = evaluable[~evaluable.primary_category.isin(LABELS)].copy()
    p, r, f1, support = precision_recall_fscore_support(
        usable.human_label, usable.primary_category, labels=LABELS, zero_division=0)
    correct = int((usable.human_label == usable.primary_category).sum())
    result = {
        "repositories_in_sample": len(m),
        "human_adjudicable_repositories": len(evaluable),
        "human_unknown_excluded": len(m)-len(evaluable),
        "usable_predictions": len(usable),
        "abstentions": len(abstain),
        "correct": correct,
        "incorrect": len(usable)-correct,
        "selective_accuracy": float(accuracy_score(usable.human_label, usable.primary_category)),
        "evaluation_coverage": len(usable)/len(evaluable),
        "end_to_end_exact_match_yield": correct/len(evaluable),
        "macro_precision_14_classes": float(np.mean(p)),
        "macro_recall_14_classes": float(np.mean(r)),
        "macro_f1_14_classes": float(np.mean(f1)),
        "weighted_f1_14_classes": float(np.average(f1, weights=support)),
    }
    pd.DataFrame({"category": LABELS, "human_support": support,
        "classifier_prediction_count": [(usable.primary_category == x).sum() for x in LABELS],
        "precision": p, "recall": r, "f1": f1}).to_csv(out/"per_category_metrics.csv", index=False)
    m.to_csv(out/"joined_evaluation_data.csv", index=False)
    abstain.to_csv(out/"abstentions.csv", index=False)
    (out/"metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
if __name__ == "__main__": main()
