# GitSkills reuse across GitHub repositories

**UMass CMPSCI 520 · Team International Coders**

Ali Rabeea, Aryan Parekh, Ansh Verma and Kevin Tang

**RQ1.** How concentrated is exact skill-content reuse across GitHub repositories?

**RQ1 extension.** How does sample reuse vary by predicted repository purpose, and how sensitive is it to category assignment?

| Directory | Contents |
| --- | --- |
| [data](data/README.md) | Release acquisition, frozen-input checksums, and sample preparation |
| [RQ1](RQ1) | Original SQLite analysis, verification, census tables, and figures |
| [repository_classifier](repository_classifier) | V3 inference, frozen predictions, reference annotations, and evaluation |
| [RQ1_Extension](RQ1_Extension) | Frozen hash placements, category estimates, projections, sensitivity analysis, and figures |

## Setup

The saved-data workflow and automated tests were verified on macOS 27.0.1 (Apple silicon) with Python 3.11.17 and the pinned dependencies. Linux, Windows, Intel macOS, and other Python versions remain unverified. Run the commands from the repository root in the same shell. The saved-data workflow runs on CPU. Budget at least 50 GB of disk space for the SQLite release, temporary space, and exports. Fresh inference uses local Ollama and needs about 16 GB of model memory plus runtime overhead. [Model card](https://huggingface.co/openai/gpt-oss-20b)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MPLCONFIGDIR="$PWD/.work/matplotlib"
```

## Workflow 1 · Saved predictions and inputs

This regenerates the census concentration tables from the saved histogram and recorded occurrence counts. It also recalculates sample metrics, category estimates, Wilson projections, paired sensitivity, and the official adjudicated classifier evaluation. The extension checks all 14 assignable purpose categories, including empty categories. `unknown` is an abstention state, not a fifteenth purpose category.

```bash
RUN=.work/saved
python data/scripts/verify_frozen.py
python RQ1/scripts/verify_full.py --saved-output "$RUN/full"
python repository_classifier/scripts/evaluate_classifier.py --output "$RUN/classifier"
python RQ1_Extension/scripts/analyze_predictions.py \
  --sensitivity-annotations repository_classifier/data/human_annotation_master.csv \
  --output "$RUN/extension" --verify
```

To run the primary extension alone, omit `--sensitivity-annotations` and use a fresh output directory. The primary analysis uses predictions and placements only.

## Workflow 2 · Original GitSkills release

GitSkills v1.0.0 is the July 2026 snapshot. Its official SQLite file is `agent_skills_release.db` (44,388,249,600 bytes). The authors publish the database on Zenodo and the table-by-table Parquet mirror on Hugging Face. See [data/README.md](data/README.md) for the exact release checksums, schema, and pinned Hugging Face download command. [SQLite release](https://zenodo.org/records/21875637) · [Hugging Face dataset](https://huggingface.co/datasets/mvaccargiu/gitskills)

```bash
RUN=.work/raw
python data/scripts/acquire_gitskills.py
python RQ1/scripts/full_rq1.py --db data/raw/agent_skills_release.db \
  --output-dir "$RUN/full" --expected-full
python RQ1/scripts/verify_full.py --raw-results "$RUN/full"
python data/scripts/prepare_sample.py --db data/raw/agent_skills_release.db \
  --rq1-results "$RUN/full" --output "$RUN/inputs"
python repository_classifier/scripts/evaluate_classifier.py --output "$RUN/classifier"
python RQ1_Extension/scripts/analyze_predictions.py \
  --placements "$RUN/inputs/sample_placements.csv" \
  --sensitivity-annotations repository_classifier/data/human_annotation_master.csv \
  --output "$RUN/extension" --verify
```

The recorded SQLite verification used a local copy matching the publisher's MD5 and the recorded SHA-256. It reproduced the census summary and all 12 historical table checksums, including the decompressed placement export. Sample preparation matched all 1,100 ordered IDs and 9,647 placements, including multiplicities and full-release hash frequencies. The Parquet mirror has an earlier independent aggregate check. A new full transfer and a new Parquet scan were outside the submission verification. [SQLite and Parquet verification records](RQ1/results/verification)

> **Classifier development environment:** The repository classifier was developed on a Windows machine, and PowerShell was used to run the classifier commands. The classifier code and workflow were developed and exercised in that environment. The shell examples below use Bash-style syntax for readability; when running them in PowerShell, use PowerShell syntax for variables, environment activation, and path handling.

### Fresh classifier inference · full 1,100-repository run

This section documents how to run V3 inference from the prepared 1,100-repository sample. It is separate from **reproducing the reported evaluation**, which uses the frozen predictions and does not require an LLM run.

#### 1. Install and start Ollama

Install Ollama using the official instructions for your operating system: [ollama.com/download](https://ollama.com/download). The project was verified on macOS; Windows and Linux setup has not been independently verified for this package.

Pull the model:

```bash
ollama pull gpt-oss:20b
ollama list
```

Ollama normally runs as a background service after installation on macOS and Windows. On Linux, start the service in a separate terminal if it is not already running:

```bash
ollama serve
```

Confirm that the local Ollama API responds:

```bash
curl http://127.0.0.1:11434/api/tags
```

The response should list `gpt-oss:20b`. Fresh inference needs approximately 16 GB of model memory plus runtime overhead. See the [gpt-oss:20b model card](https://huggingface.co/openai/gpt-oss-20b).

#### 2. Prepare the 1,100-repository input

Run **Workflow 2 · Original GitSkills release** through `data/scripts/prepare_sample.py`. That step creates the sample inputs under `.work/raw/inputs`, including:

- `sample_metadata.csv` — the repository metadata consumed by the classifier.
- `sample_placements.csv` — the frozen sample artifact placements used by the RQ1 extension.

The sample is a simple random sample without replacement of 1,100 repositories, selected with seed 520 from the documented eligible population. See [Sampling and statistical methods](#sampling-and-statistical-methods) and the [sampling manifest](RQ1/results/classification/v32_1100/sampling_metadata.json).

#### 3. Run the classifier on the full sample

Run the following from the repository root, in the same shell used for the setup and sample-preparation commands:

```bash
RUN=.work/raw
mkdir -p "$RUN/fresh"

python repository_classifier/scripts/classify_v3.py run-with-llm \
  --input "$RUN/inputs/sample_metadata.csv" \
  --store "$RUN/fresh/predictions.sqlite" \
  --ollama-model gpt-oss:20b \
  --scope all \
  --max-calls 1100
```

`--scope all` selects all eligible input records, and `--max-calls 1100` caps the number of LLM calls at 1,100. It does not guarantee 1,100 successful model responses. The SQLite store checkpoints progress so the run can be inspected and resumed.

#### 4. Check progress, resume, and export predictions

Check the run status:

```bash
python repository_classifier/scripts/classify_v3.py status \
  --store "$RUN/fresh/predictions.sqlite"
```

Inspect `llm_attempts_by_status` in the status output. If the run was interrupted, rerun the same `run-with-llm` command with the same input, SQLite store, and model to resume. To retry failed requests, add `--retry-failed` to that command.

Export the saved predictions:

```bash
python repository_classifier/scripts/classify_v3.py export \
  --store "$RUN/fresh/predictions.sqlite" \
  --output "$RUN/fresh/classifier_predictions.csv"
```

#### 5. Evaluate the fresh predictions and run the category analysis

```bash
python repository_classifier/scripts/evaluate_classifier.py \
  --predictions "$RUN/fresh/classifier_predictions.csv" \
  --output "$RUN/fresh/classifier"

python RQ1_Extension/scripts/analyze_predictions.py \
  --placements "$RUN/inputs/sample_placements.csv" \
  --predictions "$RUN/fresh/classifier_predictions.csv" \
  --sensitivity-annotations repository_classifier/data/human_annotation_master.csv \
  --output "$RUN/fresh/extension"
```

A one-request smoke test verified inference, checkpointing, and export with `gpt-oss:20b` (local digest prefix `17052f91a42e`). A separate fresh run stopped after 36 successful responses. The reported evaluation below uses the frozen predictions, not that partial fresh run. Fresh results may vary by model digest, Ollama version, or failed requests. The saved reference checks apply to the historical predictions. See the [frozen predictions](repository_classifier/results/classifier_predictions.csv).

### Classifier purpose, evidence, and taxonomy

The repository classifier assigns one of **14 purpose categories** to each sampled GitHub repository when the available evidence supports a category. `unknown` is an **abstention state**, not a purpose category and not an assumed fifteenth category. It is used when the available evidence is insufficient or does not support a sufficiently grounded assignment. The taxonomy reference file is [`taxonomy_15_categories.md`](repository_classifier/data/taxonomy_15_categories.md); its `unknown` entry documents the abstention convention, while the 14 remaining labels are the assignable purpose categories. The [annotation guidelines](repository_classifier/data/annotation_guidelines.md) describe the reference-labeling process.

The submission workflow uses V3 code from commit `968f13d60b1fe7670dffb32617b1ea6842bf480f`. V3 seeds unvalidated rule suggestions and uses structured local Ollama inference with temperature 0, thinking disabled, and output caps of 900 and 1,200 tokens. See the [V3 inference code](repository_classifier/scripts/v3_infer.py).

### Reproduce the reported classifier evaluation

For the reported results, use the frozen predictions and run the evaluation script in **Workflow 1 · Saved predictions and inputs**. This is the recommended replication path: it does not require downloading or running the LLM again.

```bash
RUN=.work/saved
python repository_classifier/scripts/evaluate_classifier.py --output "$RUN/classifier"
```

The frozen prediction file is [`classifier_predictions.csv`](repository_classifier/results/classifier_predictions.csv). The official evaluation report and its detailed metric definitions are in [`FINAL_EVALUATION_README.md`](RQ1/results/classification/v32_1100/evaluation/FINAL_EVALUATION_README.md). The [adjudication overlay](repository_classifier/data/adjudication_overrides.csv) reconstructs the reviewed labels from the frozen initial annotations. Use `--supplied-labels` with the evaluation script to reproduce the comparison before adjudication.

All 1,100 saved records report classifier `3.0.0`, taxonomy `v2-2026-11`, and `description_only`, with empty supervised-model fields. Replaying the repository ID, description, and language reproduces every saved rule category, score, and margin. The recorded metadata level excludes populated topic, README, and root-file fields. Optional skill evidence, feature aggregates, the exact Ollama build, and the original model digest remain unverified because the original prompt logs are unavailable.

| Evaluation metric | Official adjudicated evaluation | Before adjudication |
| --- | ---: | ---: |
| Repositories sampled | 1,100 | 1,100 |
| Reference records evaluated | 1,099 | 1,100 |
| Usable predictions | 1,004 | 1,004 |
| Correct / incorrect usable predictions | 693 / 311 | 693 / 311 |
| Abstentions | 95 | 96 |
| Selective accuracy · correct / usable | 69.02% | 69.02% |
| Coverage · usable / evaluated | 91.36% | 91.27% |
| Exact-match yield · correct / evaluated | 63.06% | 63.00% |

The original adjudication reviewed seven low-confidence records. It assigned `Ensea-upb/compass-v2` the reference status `unknown` because the repository was inaccessible and its supplied description did not establish its purpose. `unknown` is an abstention, not one of the 14 purpose categories. The official evaluator excludes this record from class-based metrics. It remains in the extension sample.

The official category scores evaluate the 14 purpose categories using the 1,004 usable predictions and assign zero to undefined classes. Macro precision, recall, and F1 are 70.73%, 54.28%, and 57.50%. Weighted F1 is 68.09%. The confusion matrix includes the 95 adjudicable abstentions. The supplementary end-to-end metrics count them as missed labels. The research handoff describes prior AI assistance with the supplied reference labels. Independent human verification and inter-annotator agreement remain unestablished. See the [original evaluation](RQ1/results/classification/v32_1100/evaluation/FINAL_EVALUATION_README.md), [annotation guidelines](repository_classifier/data/annotation_guidelines.md), and [research handoff](RQ1_Extension/RQ1_Research_Handoff.pdf).

### Re-run classifier inference (optional)

Fresh inference is separate from reproducing the reported evaluation. It requires the local Ollama service and the `gpt-oss:20b` model. Follow the commands in **Fresh classifier inference** above to generate a new prediction file, then evaluate that file. Fresh results may vary by model digest, Ollama version, or failed requests; they are not expected to match the frozen reference predictions exactly.

## Sampling and statistical methods

The sampling manifest records a simple random draw without replacement of 1,100 repositories from 132,379 eligible repositories using seed **520**. Eligibility requires a nonblank description and language and at least one artifact with `content_fetched = 1`. Sorting distinct repository IDs case-sensitively and using `random.Random(520).sample` reproduces the original order. The sample size was checked with a power analysis for a two-sided comparison of means with a finite-population correction (N = 132,379): with α = 0.05 and power 0.80, n = 1,100 can detect a standardized effect of about d ≈ 0.084 (Cohen's d). See Section 3.3 of the report. [Original sampling manifest](RQ1/results/classification/v32_1100/sampling_metadata.json)

- **Full RQ1.** A file occurrence is an artifact row. A placement is a distinct `(file_sha, repo_full_name)` pair. A hash in `r` repositories has `r − 1` additional placements. The Gini and top-percentile shares measure the concentration of these additional placements.
- **Category reuse.** For each of the 14 predicted purpose categories, divide its unique hashes that occur in at least two repositories anywhere in the fixed sample by all unique hashes found in that category. `unknown` predictions are abstentions and are not treated as a fifteenth purpose category. The analysis retains the abstaining repositories in the sample-level accounting; consult the category output and analysis script for how abstentions are represented in the overall totals. A hash may appear in multiple category denominators. The `ALL` row counts each sample hash once.
- **Reuse uncertainty.** Delete one repository at a time from the entire sample and recompute each numerator and denominator. The jackknife standard error uses `sqrt((n−1)/n × sum((θᵢ−mean(θ))²))`. The 95% interval uses the t critical value with `n−1` degrees of freedom, clipped to [0, 1]. Missing or zero-variance intervals are blank. The intervals are conditional on assigned categories and do not directly correct classification errors.
- **Population projections.** Scale each predicted category share and its marginal 95% Wilson score interval by 132,379 eligible repositories. The 282,200-record scenario assumes the same category mix beyond eligibility. Both scenarios project the 14 purpose-category assignments; abstentions are tracked separately and are not treated as a purpose category. The projections depend on sample representativeness. Sample reuse rates depend on the matching universe and cannot be scaled to the full dataset.
- **Sensitivity.** Reassign those same repositories using the supplied reference labels and compare category reuse rates and counts. Paired jackknife intervals use the predicted-minus-reference differences computed for the same deletion. The comparator also retains the reference category counts and projections used in the earlier presentation. This comparison measures sensitivity to assignment, and the reference annotations have their own uncertainty.

## Expected results

| Full-dataset RQ1 metric | Value |
| --- | ---: |
| Repository records | 282,200 |
| File occurrences | 3,797,117 |
| Unique skill contents | 1,877,981 |
| Distinct hash/repository placements | 3,127,142 |
| Hashes shared across repositories | 306,088 |
| Additional repository placements | 1,249,161 |
| Cross-repository reuse | 16.2988% |
| Contents in a single repository | 83.7012% |
| Gini of additional placements | 0.943034 |
| Top 1% share of additional placements | 51.9451% |
| Maximum repositories per hash | 951 |

The sample contains 10,575 file occurrences, 9,647 placements, and 9,505 unique hashes. Of these, 113 recur across repositories (1.19%, approximate 95% CI 0.14%–2.23%). The category table reports repository and hash counts, reuse estimates and intervals, and both population projections. [Category results](RQ1_Extension/results/reference/predicted_category_rq1.csv) · [Paired sensitivity results](RQ1_Extension/results/sensitivity/label_sensitivity_comparison.csv)

## Generate figures and tables

Set `RUN=.work/saved` or `RUN=.work/raw` to match the completed workflow. Each figure generator writes PNG and PDF.

```bash
python RQ1/scripts/plot_rq1.py --results "$RUN/full" --output "$RUN/figures/full"
python RQ1/scripts/plot_rq1.py --results "$RUN/extension/sample" \
  --output "$RUN/figures/sample" --title Sample --compare-with "$RUN/full"
python repository_classifier/scripts/plot_evaluation.py \
  --results "$RUN/classifier" --output "$RUN/figures/classifier"
python RQ1_Extension/scripts/plot_extension.py \
  --results "$RUN/extension" --output "$RUN/figures/extension"
```

The historical reference-label comparison weights repositories equally in its fixed-reference statistic and uses full-release hash frequencies. The size-matched check draws 500 subsets of 50 repositories per qualifying category with seed 42. Its resampling percentiles describe the draws. Run both commands below to add these tables and figures.

```bash
python RQ1_Extension/scripts/historical_sensitivity.py --output "$RUN/extension"
python RQ1_Extension/scripts/plot_extension.py \
  --results "$RUN/extension" --output "$RUN/figures/extension"
```

## Verification and limitations

```bash
python -m unittest discover -s RQ1/tests -v
python -m unittest discover -s repository_classifier/tests -v
python -m unittest discover -s RQ1_Extension/tests -v
python -m unittest discover -s RQ1_Extension/extensions -v

# Optional raw-release checks.
python RQ1/scripts/validate_rq1.py --results .work/raw/full \
  --db data/raw/agent_skills_release.db --out .work/raw/validation
python RQ1_Extension/scripts/verify_historical_comparator.py \
  --db data/raw/agent_skills_release.db --output .work/historical_sensitivity
```

The [historical comparator](RQ1_Extension/results/sensitivity/historical_raw_verification.json) matched 175 numeric values across 15 scopes and reconciled 20 explicitly defined conventions for undefined metrics. For SQLite temporary storage, set `TMPDIR` to a volume with free space. For Ollama preflight, check the local service at `127.0.0.1:11434` and the installed model name.

The census spot check located all 105 selected artifact rows spanning 55 hashes. All 31 rows with available file text matched their Git blob hashes. The other 74 rows lacked text for an independent check. The archived AI-assisted sheet covers the 31 available files and carries their preliminary assessments over to eight additional rows with the same hashes. The manual review fields are blank, with zero completed human reviews. These records document a preliminary content check. [Validation records](RQ1/results/validation)

Exact hashes detect byte identity. Modified copies, copying direction, and skill quality require other evidence. GitHub code-search coverage and metadata eligibility limit generalization. The publisher's pilot used a deterministic sample of 13,000 hashes for engineering validation. The extension uses a separate repository sample. Rare categories have wide or unestimable intervals.
