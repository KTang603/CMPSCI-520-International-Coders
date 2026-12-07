# GitSkills Repository Classifier v2 — implementation

This is a runnable **add-on** to the existing `repository_classifier/classify.py`. It follows the November 2026 *GitSkills Repository Classification — End-to-End Improvement & Implementation Plan*.

The original `classify.py`, its in-progress `gpt-oss:20b` job, and existing CSV predictions are **never overwritten**. New v2 predictions use a separate SQLite checkpoint store and can be exported as CSV.

## Capabilities implemented

1. Dataset audit: row count, case-insensitive duplicate GitHub repository IDs, metadata completeness, baseline prediction counts.
2. Deduplication: merge duplicate IDs and log conflicting metadata. No arbitrary deletion of rich fields.
3. Offline enrichment: inspect actual local GitSkills SQLite schema; aggregate **real** `artifacts` file paths and counts; optionally extract actual text if a suitable text column exists. Does not hallucinate README contents.
4. Optional GitHub enrichment: bounded REST API requests for description/topics/README/root files, token support (`GITHUB_TOKEN`), rate-limit backoff, retry, per-repo persistent cache; prioritize repos lacking descriptions. Only public repositories. Not needed for the first offline stages.
5. Taxonomy and annotation: immutable category names reused from original classifier; definitions, reviewer guide, uniform random blind sample, independent reviewers, adjudicated labels, basic agreement audit.
6. Models: original rule classifier, group-aware 70/15/15 supervised split, TF-IDF + Logistic Regression vs TF-IDF + LinearSVC, grouped cross-validation calibration, threshold selected on validation, untouched test metrics.
7. Selective local Ollama fallback on unresolved cases; evidence-based structured JSON. Ollama suggestions require human review until independently validated; self-reported confidence is **not** treated as measured accuracy.
8. Active learning: blind targeted difficult-case sampling, preserving independent test data.
9. Full-dataset execution: SQLite checkpoint/resume, bounded LLM calls, transaction checkpoints, model/input fingerprint guards, statuses, versioned metadata, retry failed cases, final CSV export.
10. Evaluation: accuracy, per-class precision/recall/F1, macro-F1, confusion matrix, selective accuracy, processing/automatic coverage, metadata-group breakdown, paired v1 vs v2 comparison.

## Install safely in your repository

Extract `GitSkills_Classifier_v2_Overlay.zip` from the **repository root**. The archive includes only new v2 files under `repository_classifier/`; it does not contain or overwrite your existing `classify.py`.

```bash
cd ~/Documents/Masters/CS520/CMPSCI-520-International-Coders
source .venv/bin/activate
python3 -m pip install -r repository_classifier/requirements-v2.txt
python3 -m unittest discover -s repository_classifier/tests -p 'test_v2.py' -v
```

Python **3.9+**. Rules, audits, enrichment, sampling, basic predictions and local SQLite do not require scikit-learn. `train`, `run --model` and `evaluate` require scikit-learn.

## Recommended pipeline for your real 282K CSV and local SQLite

All example outputs are **new files** in `RQ1/results/classification/v2/`.

### 1. Audit + deduplicate

```bash
mkdir -p RQ1/results/classification/v2

python3 repository_classifier/classify_v2.py audit \
  --input RQ1/results/classification/repositories.csv \
  --output RQ1/results/classification/v2/audit.json

python3 repository_classifier/classify_v2.py dedupe \
  --input RQ1/results/classification/repositories.csv \
  --output RQ1/results/classification/v2/repositories_unique.csv \
  --report RQ1/results/classification/v2/duplicate_report.json
```

In the supplied snapshot: **282,200** CSV rows, **282,191** distinct case-insensitive repository IDs, **9** duplicated rows, and **113,141** rows without descriptions. These are measured input properties, not prediction accuracy.

### 2. Inspect local DB; enrich real SKILL paths

```bash
python3 repository_classifier/classify_v2.py inspect-db \
  --db data/raw/agent_skills_release.db \
  --output RQ1/results/classification/v2/sqlite_schema.json

python3 repository_classifier/classify_v2.py enrich-local \
  --db data/raw/agent_skills_release.db \
  --input RQ1/results/classification/v2/repositories_unique.csv \
  --output RQ1/results/classification/v2/repositories_local.csv
```

If `inspect-db` confirms an actual `artifacts` text column (one of `content`, `file_content`, `raw_content`, `text_content`, `body`), you may add `--include-content --rebuild-cache` to extract genuine README or SKILL excerpts when file records support them. Otherwise the script attaches paths only. `enrich-local` may require significant free disk space for the SQLite source sort and temporary evidence cache.

### 3. Optional bounded GitHub enrichment

GitHub metadata requires live API calls and can take a long time at 282K scale. Start with a small cap. Do **not** put API tokens into source files.

```bash
export GITHUB_TOKEN='YOUR_GITHUB_PERSONAL_ACCESS_TOKEN'  # optional; never commit

python3 repository_classifier/classify_v2.py enrich-github \
  --input RQ1/results/classification/v2/repositories_local.csv \
  --output RQ1/results/classification/v2/repositories_enriched.csv \
  --cache-dir RQ1/results/classification/v2/github_cache \
  --max-repos 250
```

The cache is persistent; rerunning can fetch the next batch and reapply previously cached data. If you do not run this step, substitute `repositories_local.csv` for `repositories_enriched.csv` in later commands. GitHub `readme`, topics and file structures are external source evidence and may be missing/inaccessible for some repositories.

### 4. Make independent human labels

```bash
python3 repository_classifier/classify_v2.py sample \
  --input RQ1/results/classification/v2/repositories_enriched.csv \
  --output RQ1/results/classification/v2/annotation_sheet.csv \
  --size 1000 --seed 42
```

Two reviewers independently label rows, then populate **`adjudicated_label`** (see `v2_docs/ANNOTATION_GUIDE.md`). Do not use the existing heuristic or LLM predictions to fill gold labels.

```bash
python3 repository_classifier/classify_v2.py annotations \
  --input RQ1/results/classification/v2/annotation_sheet.csv \
  --output RQ1/results/classification/v2/annotation_report.json
```

### 5. Train, calibrate, evaluate on untouched test split

```bash
python3 repository_classifier/classify_v2.py train \
  --input RQ1/results/classification/v2/annotation_sheet.csv \
  --output-dir RQ1/results/classification/v2/model \
  --label-column adjudicated_label --min-precision 0.90
```

The selected classifier is `model/classifier_v2.joblib`; accuracy, class reports, and train/validation/test sizes are in `model/benchmark.json`; the grouped split is in `model/split_assignments.csv`. Do **not** load `.joblib` model files from untrusted sources (pickle execution risk). If split or grouped calibration fails due to rare classes, collect more diverse human labels. The command does not silently use training predictions as validation or gold data.

### 6. Smoke test and execute full dataset (with bounded Ollama fallback)

Start with a *new* store for the smoke run:

```bash
python3 repository_classifier/classify_v2.py run \
  --input RQ1/results/classification/v2/repositories_enriched.csv \
  --model RQ1/results/classification/v2/model/classifier_v2.joblib \
  --output-store RQ1/results/classification/v2/smoke.sqlite \
  --ollama-model gpt-oss:20b --max-llm-calls 10 --limit 100
```

For the full run, choose a **different store** and an explicit maximum number of expensive local LLM calls:

```bash
python3 repository_classifier/classify_v2.py run \
  --input RQ1/results/classification/v2/repositories_enriched.csv \
  --model RQ1/results/classification/v2/model/classifier_v2.joblib \
  --output-store RQ1/results/classification/v2/predictions.sqlite \
  --ollama-model gpt-oss:20b --max-llm-calls 1000 \
  --checkpoint-every 10
```

Run the **same command again** after interruption: it reads already saved rows and skips them. The same input/model/config fingerprint is enforced, so do not change input files or call budgets halfway through; create a new store for a new experiment. Transactions commit every 10 results here; an abrupt crash may repeat up to 9 uncommitted LLM calls. If the endpoint fails, use `--retry-failed` with the same settings and an available LLM call budget. Stop with `Ctrl+C`, not by deleting the store.

Observe progress in another terminal:

```bash
python3 repository_classifier/classify_v2.py status \
  --store RQ1/results/classification/v2/predictions.sqlite
```

Export at any point (snapshot), or at completion:

```bash
python3 repository_classifier/classify_v2.py export \
  --store RQ1/results/classification/v2/predictions.sqlite \
  --output RQ1/results/classification/v2/predictions.csv
```

You can run a cheap baseline-only test before collecting gold labels, but **all unvalidated rule outputs are marked as requiring human review**:

```bash
python3 repository_classifier/classify_v2.py run \
  --input RQ1/results/classification/v2/repositories_unique.csv \
  --output-store RQ1/results/classification/v2/rules_baseline.sqlite \
  --baseline-only --allow-unvalidated-rules --limit 100
```

### 7. Evaluate/compare on untouched test data

```bash
python3 repository_classifier/classify_v2.py evaluate \
  --store RQ1/results/classification/v2/predictions.sqlite \
  --ground-truth RQ1/results/classification/v2/annotation_sheet.csv \
  --split-assignments RQ1/results/classification/v2/model/split_assignments.csv \
  --subset test \
  --output RQ1/results/classification/v2/evaluation_test.json

python3 repository_classifier/classify_v2.py compare \
  --baseline RQ1/results/classification/repository_predictions_llm.csv \
  --store RQ1/results/classification/v2/predictions.sqlite \
  --ground-truth RQ1/results/classification/v2/annotation_sheet.csv \
  --split-assignments RQ1/results/classification/v2/model/split_assignments.csv \
  --subset test \
  --output RQ1/results/classification/v2/comparison_test.json
```

The old v1 CSV path is the one previously used by your live `gpt-oss:20b` job. Do not read it as a finished baseline until its run is complete and rows/coverage are checked. Note that automatic coverage and selective accuracy are both required; neither alone establishes classifier quality. A true external final test sample is preferable for stronger claims.

### 8. Active learning (separate from test set)

```bash
python3 repository_classifier/classify_v2.py active-sample \
  --input RQ1/results/classification/v2/repositories_enriched.csv \
  --store RQ1/results/classification/v2/predictions.sqlite \
  --output RQ1/results/classification/v2/active_review.csv \
  --size 300
```

Manually adjudicate those difficult cases to enlarge training data, while keeping the original test untouched. A new model must be saved with a new versioned model artifact and predictions should use a **new** SQLite store.

## Status meanings

- `automatically_classified`: a validated rule category or trained ML prediction passed a **validation-selected** threshold. **Actual test-set reliability must still be measured.**
- `needs_review`: candidate exists, but rule/LLM acceptance is not independently verified.
- `insufficient_evidence`: cannot justify a category from provided evidence.
- `failed`: execution error; fix the cause and optionally retry.

## Important study limitations

- Full **processing** is different from high-quality **classification**. Some repositories should remain unknown.
- `agent_skill_collection`, `template_scaffold`, and `catalog_collection` categorize **repository purpose**, not observed copying/scaffolding/catalog propagation for RQ2.
- Random audit samples and targeted active-learning samples have different statistical meanings.
- No numerical accuracy claims should be made before actual human adjudication and holdout evaluation.
- Version files, test outputs, taxonomy, annotation decisions, feature schema, GitSkills snapshot, and Ollama model for reproducible reporting.

## Tested here

- 12 offline unit/integration tests pass.
- Actual 28 MB repository metadata snapshot audited: 282,200 rows, 282,191 unique IDs, nine duplicates, 113,141 missing descriptions.
- Full-scale SQLite data was not present in this execution environment; `inspect-db` and `enrich-local` were tested against a schema-compatible fixture, **not against your 44 GB local DB**.
- End-to-end supervised training/inference/checkpoint/export/test-set evaluation/paired v1 comparison passed on synthetic labeled data. The synthetic metrics **are not research results**.
- Live GitHub API and Ollama availability were **not** tested here; no credentials or local model access were available in this environment.
