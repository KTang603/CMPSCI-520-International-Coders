import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report


TEXT_FIELDS = [
    "repo_full_name", "github_description", "github_topics",
    "github_readme", "github_root_files"
]

NUMERIC_FIELDS = [
    "artifact_count", "skill_file_count", "unique_skill_names",
    "unique_skill_descriptions", "content_count",
    "valid_frontmatter_count", "description_count",
    "skills_dir_count", "canonical_count", "other_location_count",
    "script_count", "reference_count", "unique_skill_paths",
    "median_body_chars", "max_body_chars", "github_stars",
    "github_forks", "log_skill_file_count", "content_coverage",
    "frontmatter_coverage", "description_coverage", "skills_dir_ratio",
    "canonical_ratio", "name_diversity", "description_diversity",
    "unique_file_hashes", "duplicate_file_occurrences",
    "duplicate_file_ratio"
]


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def text_value(row, key):
    return str(row.get(key) or "").strip()


def make_text(row):
    parts = []
    for key in TEXT_FIELDS:
        value = text_value(row, key)
        if value:
            parts.append(value[:12000])
    return " ".join(parts)


def number(row, key):
    try:
        value = float(row.get(key, ""))
        if np.isfinite(value):
            return value
    except (ValueError, TypeError):
        pass
    return 0.0


class TextSelector(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [make_text(row) for row in X]


class NumericSelector(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = []
        for row in X:
            features = {}
            for key in NUMERIC_FIELDS:
                value = number(row, key)
                features[key] = np.log1p(max(0.0, value))
            for key in ("github_is_fork", "github_archived",
                        "base_metadata_available", "github_enrichment_available",
                        "readme_available", "root_files_available"):
                value = text_value(row, key).lower()
                features[key] = float(value in ("true", "1", "yes"))
            result.append(features)
        return result


def make_pipeline(classifier):
    combined = FeatureUnion([
        ("text", Pipeline([
            ("select", TextSelector()),
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=85000,
                sublinear_tf=True,
                strip_accents="unicode"
            ))
        ])),
        ("numeric", Pipeline([
            ("select", NumericSelector()),
            ("dict", DictVectorizer())
        ]))
    ])
    return Pipeline([
        ("features", combined),
        ("classifier", classifier)
    ])


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        x = self.find(x)
        y = self.find(y)
        if x != y:
            self.parent[y] = x


def assign_groups(rows):
    """Keep same-owner and duplicate-content repositories in one split."""
    uf = UnionFind(len(rows))
    owners, texts, similar = {}, {}, {}

    for i, row in enumerate(rows):
        repo = text_value(row, "repo_full_name").lower()
        owner = repo.split("/")[0] if "/" in repo else repo

        evidence_parts = [
            text_value(row, key).lower()
            for key in ("github_description", "github_topics",
                        "github_readme", "github_root_files")
            if text_value(row, key)
        ]
        normalized_text = re.sub(
            r"\s+", " ", " ".join(evidence_parts)
        ).strip()
        text_hash = (
            hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
            if normalized_text else None
        )

        body = (
            text_value(row, "github_readme")
            or text_value(row, "github_description")
        ).lower()
        body = re.sub(r"[^a-z\s]", "", body)
        body = re.sub(r"\s+", " ", body).strip()

        entries = [(owners, owner)]
        if text_hash:
            entries.append((texts, text_hash))
        if len(body) >= 120:
            body_hash = hashlib.sha256(body[:2000].encode("utf-8")).hexdigest()
            entries.append((similar, body_hash))

        for mapping, key in entries:
            if key in mapping:
                uf.union(i, mapping[key])
            else:
                mapping[key] = i

    return [uf.find(i) for i in range(len(rows))]


def main():
    parser = argparse.ArgumentParser(
        description="V3.2 hybrid text + artifact-feature classifier"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label-column", default="adjudicated_label")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-precision", type=float, default=0.80)
    args = parser.parse_args()

    rows = read_rows(args.input)
    seen = {}
    data = []
    labels = []
    excluded_unknown = 0

    for row in rows:
        label = text_value(row, args.label_column)
        if not label:
            continue
        if label == "unknown":
            excluded_unknown += 1
            continue

        repo = text_value(row, "repo_full_name").lower()
        if not repo:
            continue
        if repo in seen:
            if seen[repo] != label:
                raise ValueError("Conflicting labels for " + repo)
            continue

        seen[repo] = label
        data.append(row)
        labels.append(label)

    counts = Counter(labels)
    print("Adjudicated usable rows:", len(data))
    print("Category counts:", dict(counts))
    print("Unknown labels excluded from training:", excluded_unknown)

    if len(data) < 50 or len(counts) < 2:
        raise ValueError(
            "Need at least 50 adjudicated non-unknown rows across 2+ categories."
        )

    groups = assign_groups(data)
    distinct_groups = {
        lab: {g for lab2, g in zip(labels, groups) if lab2 == lab}
        for lab in set(labels)
    }
    sparse = {
        lab: len(group_ids)
        for lab, group_ids in distinct_groups.items()
        if len(group_ids) < 6
    }
    if sparse:
        raise ValueError(
            "Too few independent owner/content groups per category: "
            + str(sparse)
        )

    indices = np.arange(len(data))
    all_labels = set(labels)
    split_found = False

    for attempt in range(250):
        outer = GroupShuffleSplit(
            n_splits=1, test_size=0.30,
            random_state=args.seed + attempt * 3
        )
        train_idx, rest_idx = next(
            outer.split(indices, labels, groups)
        )

        rest_groups = [groups[i] for i in rest_idx]
        rest_labels = [labels[i] for i in rest_idx]

        inner = GroupShuffleSplit(
            n_splits=1, test_size=0.50,
            random_state=args.seed + attempt * 3 + 1
        )
        val_rel, test_rel = next(
            inner.split(rest_idx, rest_labels, rest_groups)
        )
        val_idx = rest_idx[val_rel]
        test_idx = rest_idx[test_rel]

        distributions = [
            Counter(labels[i] for i in idx)
            for idx in (train_idx, val_idx, test_idx)
        ]
        if all(all_labels.issubset(dist) for dist in distributions):
            split_found = True
            break

    if not split_found:
        raise ValueError(
            "Could not create nonleaking 70/15/15 splits with all categories "
            "represented. Collect more diverse adjudicated labels."
        )

    train_groups = {groups[i] for i in train_idx}
    val_groups = {groups[i] for i in val_idx}
    test_groups = {groups[i] for i in test_idx}
    if (train_groups & val_groups or train_groups & test_groups
            or val_groups & test_groups):
        raise RuntimeError("Group leakage detected across data splits.")

    print("Independent groups:", len(set(groups)))
    print("Split sizes:", {
        "train": len(train_idx),
        "validation": len(val_idx),
        "test": len(test_idx)
    })
    print("Group leakage check: passed")

    xtrain = [data[i] for i in train_idx]
    ytrain = [labels[i] for i in train_idx]
    gtrain = [groups[i] for i in train_idx]
    xval = [data[i] for i in val_idx]
    yval = [labels[i] for i in val_idx]
    xtest = [data[i] for i in test_idx]
    ytest = [labels[i] for i in test_idx]

    cv = list(StratifiedGroupKFold(
        n_splits=3, shuffle=True, random_state=args.seed
    ).split(xtrain, ytrain, gtrain))

    for train_fold, val_fold in cv:
        if (set(ytrain) != {ytrain[i] for i in train_fold}
                or set(ytrain) != {ytrain[i] for i in val_fold}):
            raise ValueError(
                "Grouped calibration folds lack category coverage. "
                "Collect more independent labels."
            )

    candidates = {
        "tfidf_numeric_logreg": LogisticRegression(
            max_iter=2000, class_weight="balanced",
            random_state=args.seed
        ),
        "tfidf_numeric_svm": LinearSVC(
            class_weight="balanced", random_state=args.seed,
            max_iter=5000
        )
    }

    results = {}
    fitted = {}
    for name, classifier in candidates.items():
        model = CalibratedClassifierCV(
            estimator=make_pipeline(classifier),
            method="sigmoid",
            cv=cv
        )
        model.fit(xtrain, ytrain)
        pred = model.predict(xval)
        confidence = model.predict_proba(xval).max(axis=1)
        results[name] = {
            "validation_accuracy": float(accuracy_score(yval, pred)),
            "validation_macro_f1": float(f1_score(
                yval, pred, average="macro", zero_division=0
            )),
            "validation_mean_confidence": float(np.mean(confidence))
        }
        fitted[name] = model
        print(name, results[name])

    chosen = max(
        results,
        key=lambda name: results[name]["validation_macro_f1"]
    )
    model = fitted[chosen]

    val_pred = model.predict(xval)
    val_conf = model.predict_proba(xval).max(axis=1)
    thresholds = sorted(set([0.0, 1.000001] + [
        round(float(v), 6) for v in val_conf
    ]))

    threshold = 1.000001
    for candidate in thresholds:
        accepted = val_conf >= candidate
        if accepted.sum() < max(10, len(yval) // 10):
            continue
        precision = np.mean(
            np.asarray(val_pred)[accepted]
            == np.asarray(yval)[accepted]
        )
        if precision >= args.min_precision:
            threshold = candidate
            break

    test_pred = model.predict(xtest)
    test_conf = model.predict_proba(xtest).max(axis=1)
    accepted = test_conf >= threshold
    selective_accuracy = (
        float(np.mean(np.asarray(test_pred)[accepted]
                      == np.asarray(ytest)[accepted]))
        if accepted.any() else None
    )
    output_pred = [
        str(p) if ok else "unknown"
        for p, ok in zip(test_pred, accepted)
    ]

    report = {
        "version": "V3.2",
        "selected_model": chosen,
        "validation_results": results,
        "confidence_threshold": float(threshold),
        "min_precision_target": args.min_precision,
        "data": {
            "usable_adjudicated_rows": len(data),
            "excluded_unknown": excluded_unknown,
            "category_counts": dict(counts),
            "split_sizes": {
                "train": len(train_idx),
                "validation": len(val_idx),
                "test": len(test_idx)
            }
        },
        "test": {
            "accuracy_before_abstention": float(
                accuracy_score(ytest, test_pred)
            ),
            "macro_f1_before_abstention": float(
                f1_score(ytest, test_pred, average="macro",
                         zero_division=0)
            ),
            "selective_accuracy": selective_accuracy,
            "coverage": float(accepted.mean()),
            "accepted": int(accepted.sum()),
            "classification_report": classification_report(
                ytest, output_pred, output_dict=True,
                zero_division=0
            )
        },
        "warning": (
            "The validation precision target is not a guarantee. "
            "Use independent test results to judge performance."
        )
    }

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "threshold": float(threshold),
        "classifier": chosen,
        "numeric_fields": NUMERIC_FIELDS,
        "text_fields": TEXT_FIELDS
    }, out / "classifier_v32.joblib")

    (out / "benchmark_v32.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    with (out / "split_assignments_v32.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["repo_full_name", "split", "gold_label"])
        for idx, split in (
            [(i, "train") for i in train_idx]
            + [(i, "validation") for i in val_idx]
            + [(i, "test") for i in test_idx]
        ):
            writer.writerow([
                data[idx]["repo_full_name"], split, labels[idx]
            ])

    print(json.dumps({
        "selected_model": chosen,
        "test_accuracy": report["test"]["accuracy_before_abstention"],
        "test_macro_f1": report["test"]["macro_f1_before_abstention"],
        "selective_accuracy": selective_accuracy,
        "test_coverage": report["test"]["coverage"],
        "model_path": str(out / "classifier_v32.joblib"),
        "report_path": str(out / "benchmark_v32.json")
    }, indent=2))


if __name__ == "__main__":
    main()
