# GitSkills Repository Classifier: Reproduction Guide

## 1. What does the classifier do in RQ1?

The classifier assigns each GitHub repository a primary category from the GitSkills taxonomy.

The taxonomy contains 15 categories:

- `agent_skill_collection`
- `application`
- `catalog_collection`
- `dataset`
- `developer_tool`
- `documentation`
- `education_tutorial`
- `infrastructure_config`
- `library_framework`
- `other`
- `personal_portfolio`
- `plugin_extension`
- `research`
- `template_scaffold`
- `unknown`

The classifier uses available repository evidence and classification logic to produce a prediction for each repository. Depending on the available evidence and configured classification stages, a prediction may be assigned automatically, marked for review, or abstained on.

### How the classifier is used in RQ1

RQ1 studies content reuse across repositories.

The classifier provides the **repository-level category labels** used to analyze content reuse by category.

The analysis combines:

1. **Repository predictions:** the primary category assigned to each repository by the classifier.
2. **Artifact data:** file content hashes (`file_sha`) and repository identifiers from the GitSkills dataset.
3. **Cross-repository matching:** repositories containing the same content hash are grouped to measure content reuse.

The RQ1 analysis then examines:

- How many unique content hashes exist.
- How many repositories contain each content hash.
- How frequently content is reused across repositories.
- How reuse is distributed across repository categories.
- Which content hashes are associated with multiple categories.
- Which content items have the highest reuse.

**Important distinction:** The classifier does not detect duplicate files itself. The RQ1 analysis uses the GitSkills artifact hashes to identify shared content. The classifier supplies the category associated with each repository.

The 1,000-repository experiment is an exploratory stress-test sample. Its category-level results should not be interpreted as validated classification accuracy.

---

## 2. Reproducing the 1,000-repository RQ1 experiment

### Prerequisites

- Python 3.12 or a compatible Python environment.
- Internet access to retrieve the GitSkills Parquet data from Hugging Face.
- The repository cloned locally.
- Run commands from the repository root directory.

### Required files

The experiment uses these files:

| File | Purpose |
|---|---|
| `RQ1/results/classification/v32/stress_test_1000_v32.csv` | Input sample containing 1,000 repositories |
| `RQ1/results/classification/v32/stress_test_1000_v32.sqlite` | SQLite store containing the 1,000 classifier predictions |
| `RQ1/scripts/gitskills_rq1_1000.py` | RQ1 analysis script |
| `data/DuckDBAPI/duckDBAPICode.py` | Connects to the remote GitSkills Parquet dataset |

The SQLite database is a generated intermediate file and is not required to be committed. It can be recreated using the instructions below.

### Step 1 — Install dependencies

From the repository root:

```powershell
python -m pip install -r repository_classifier/requirements-v2.txt
python -m pip install pandas
```

The requirements file provides the classifier dependencies, including NumPy, scikit-learn, joblib, and DuckDB. Pandas is required by the RQ1 analysis script.

### Step 2 — Generate classifier predictions

Run the V3 seed stage on the 1,000-repository sample:

```powershell
python repository_classifier/classify_v3.py seed `
  --input RQ1/results/classification/v32/stress_test_1000_v32.csv `
  --store RQ1/results/classification/v32/stress_test_1000_v32.sqlite `
  --limit 1000
```

This command:

1. Reads the 1,000 repositories from the sample CSV.
2. Runs the seed classification stage.
3. Applies the available classification rules.
4. Records predictions and processing statuses in SQLite.
5. Preserves uncertain predictions as suggestions or abstentions rather than treating them as verified categories.

No trained model or live Ollama inference is required for this particular seed-stage experiment.

**Important:** Use a fresh SQLite store path when reproducing the experiment from scratch. If an existing database already contains predictions, the classifier skips those records instead of recomputing them.

The generated database contains these tables:

- `meta` — run metadata, input information, classifier version, and taxonomy.
- `predictions` — repository identifiers and JSON prediction payloads.
- `llm_attempts` — records of LLM inference attempts, if any.

The RQ1 analysis reads `repo_full_name` and `payload` from the `predictions` table.

### Step 3 — Run the RQ1 analysis

Run:

```powershell
python RQ1/scripts/gitskills_rq1_1000.py
```

The script checks that:

- The sample contains exactly 1,000 unique repositories.
- The SQLite database contains exactly 1,000 predictions.
- The repository identifiers in the sample and prediction database match.

It then connects to the remote GitSkills dataset:

**Hugging Face dataset:** `mvaccargiu/gitskills`

The script accesses 31 artifact Parquet shards through DuckDB. The shards are resolved to remote CDN URLs; downloading all shards locally is not required.

The analysis extracts file-hash-to-repository relationships for the 1,000 sampled repositories and combines those relationships with classifier predictions.

### Step 4 — Locate the generated results

The output directory is:

```text
RQ1/results/classification/v32/rq1_1000/
```

The script generates seven files:

| Output file | Description |
|---|---|
| `summary.json` | Overall RQ1 sample statistics |
| `reuse_by_content.csv` | Reuse statistics grouped by content hash |
| `reuse_by_category.csv` | Reuse statistics grouped by content hash and category |
| `categories_per_content.csv` | Number of distinct known categories associated with each content hash |
| `category_reuse_summary.csv` | Category-level reuse summary |
| `reuse_distribution.csv` | Distribution of content reuse counts |
| `top_reused.csv` | Most reused content items |

---

## 3. Reference results from the verified 1,000-repository run

The following results were observed when running the experiment:

| Metric | Result |
|---|---:|
| Sample repositories | 1,000 |
| Classifier predictions | 1,000 |
| Repositories matched with valid content hashes | 1,000 |
| File occurrences | 8,068 |
| Unique content hashes | 7,202 |
| Distinct repository-content placements | 7,293 |
| Extra placements beyond the first occurrence | 91 |
| Singleton content hashes | 7,140 |
| Content hashes found in 2 or more repositories | 62 |
| Maximum repositories sharing one content hash | 7 |

The classifier prediction breakdown was:

| Method | Count |
|---|---:|
| `llm_unvalidated` | 972 |
| `abstained` | 25 |
| `rules_unvalidated` | 3 |

Processing statuses:

| Status | Count |
|---|---:|
| `needs_review` | 872 |
| `insufficient_evidence` | 128 |

These are exploratory results from the 1,000-repository sample. In particular, the LLM predictions are unvalidated and the experiment does not establish independently measured classification accuracy.

---

## 4. Reproduction limitations and notes

- The experiment covers the 1,000-repository stress-test sample, not the entire GitSkills dataset.
- The SQLite prediction store is generated locally and should not be committed as a required input.
- The analysis requires network access to the Hugging Face GitSkills Parquet dataset.
- The 31 Parquet shards are accessed remotely; they do not need to be downloaded as local files.
- The generated CSV and JSON outputs are derived artifacts.
- Re-running the seed stage with a fresh database can produce predictions based on the current code and environment. Exact output reproduction should therefore retain the original sample CSV, code version, and run metadata.
- The recorded run metadata identifies classifier version `3.0.0`, no trained model (`null`), and the input sample's SHA-256 hash:

```text
a3cac4d1573441f1036072a0a2773821605aa6946576f68da1fe24f1b9c0dfb0
```

For the reported RQ1 results, retain the committed sample and result artifacts as the reference outputs.

---

## 5. Scope of this guide

This guide documents the classifier's role in RQ1 and the reproducible 1,000-repository RQ1 sample analysis. It does not claim that every V1, V2, V3, or V3.2 training and inference experiment has been independently reproduced from a clean environment.

For the broader classifier implementation, see the version-specific documentation in this directory:

- `README_V2.md`
- `README_V3.md`
- `README_V3_REQUIRED_LLM.md`
