# GitSkills Repository Classifier V3 — Complete source

**Goal:** produce one auditable processing record for *every* GitSkills repository, maximize **reliable** categories through local evidence + GitHub enrichment + validated ML + selective local Ollama, and preserve an explicit `unknown` status when there is no trustworthy evidence. **Zero unsupported accuracy claims.**

This is an improved, **full-source**, additive package built on your colleague's `classifier_v2.zip`. It includes `classify.py`, all V2 files/tests and V3 source/tests. You don't need a second ZIP. `classify_v3.py` provides the incremental pipeline; `classify_v2.py` remains available for dataset audit, deduplication, local evidence extraction, human sampling, training and evaluation.

**Real-data smoke test performed:** 282,200 rows in the available GitSkills metadata export -> 282,191 unique repositories; V3 seed wrote **282,191 distinct SQLite records** with 55,722 unvalidated rule suggestions and 226,469 abstentions. This deliberately matches the colleague's baseline counts; **it is not increased accuracy**. 17 offline tests passed. GitHub live requests, the full 44 GB local SQLite artifact extraction, supervised ML training (requiring independent annotations), and Ollama on the user's Mac **have NOT been executed or verified here**.

## Install (macOS / Linux)

Extract the ZIP **into the root of the GitSkills team repo**. The ZIP has the `repository_classifier/` directory already. It can be installed on a new branch without changing RQ1/RQ2 results.

```bash
cd ~/Documents/Masters/CS520/CMPSCI-520-International-Coders
git switch -c feat/repository-classifier-v3
unzip -n ~/Downloads/GitSkills_Classifier_V3_Complete.zip
python3 -m pip install -r repository_classifier/requirements-v2.txt
python3 -m unittest discover -s repository_classifier/tests -p 'test_v*.py' -v
```

If existing files differ from the bundle, **review the diff instead of blindly overwriting them**. `unzip -n` preserves existing files. Run `python3 repository_classifier/classify_v3.py --help` to see the new commands. Windows: use `py` instead of `python3`, and extract with File Explorer or PowerShell.

## Files and variables

Use the following examples from the project root. They do not require the 44 GB database except the explicitly marked local-enrichment step. On Windows, replace `python3` with `py`.

```bash
mkdir -p RQ1/results/classification/v3
SRC=RQ1/results/classification/repositories.csv
BASE=RQ1/results/classification/v3
DB=data/raw/agent_skills_release.db
```

The original `repository_predictions_llm.csv` / V2 outputs are never overwritten by these commands.

### Stage 1 — Deduplicate, audit, extract existing GitSkills evidence

```bash
python3 repository_classifier/classify_v2.py dedupe \
  --input "$SRC" --output "$BASE/unique.csv" --report "$BASE/dedupe_report.json"
python3 repository_classifier/classify_v2.py audit \
  --input "$BASE/unique.csv" --output "$BASE/input_audit.json"
python3 repository_classifier/classify_v2.py inspect-db --db "$DB" \
  --output "$BASE/local_schema.json"
```

**If `artifacts` has `repo_full_name`, `path`, `filename`:**

```bash
python3 repository_classifier/classify_v2.py enrich-local \
  --input "$BASE/unique.csv" --db "$DB" --output "$BASE/with_local.csv"
```

This processes the local artifact table and collects real `SKILL.md` paths, file names and counts. Only use `--include-content` if `inspect-db` confirms that `artifacts` actually stores a recognized text column. Do **not** invent README text when it is absent from the release. This stage may need temporary disk space for the SQLite grouping cache; keep the source DB unchanged.

### Stage 2 — Cached public GitHub evidence (optional, but vital for better coverage)

**Start with a representative 500–1,000 repository batch.** This accesses GitHub and must respect quotas; a token is strongly recommended. Never print or commit your token.

```bash
export GITHUB_TOKEN='YOUR_TOKEN_FROM_GITHUB'  # set securely instead when possible
python3 repository_classifier/classify_v3.py github-fetch \
  --input "$BASE/with_local.csv" \
  --cache "$BASE/github_evidence.sqlite" \
  --max-repos 500 --priority random --workers 3
python3 repository_classifier/classify_v3.py github-status \
  --cache "$BASE/github_evidence.sqlite"
python3 repository_classifier/classify_v3.py github-join \
  --input "$BASE/with_local.csv" \
  --cache "$BASE/github_evidence.sqlite" \
  --output "$BASE/enriched.csv"
```

The fetch stage uses **up to three GitHub API requests** per repository (base metadata, README, root files). With 282K repositories, a full sweep can require hundreds of thousands of API requests and substantial time. Re-run `github-fetch` with further `--max-repos` batches until coverage is satisfactory. Every completed repository is cached in SQLite and skipped on later runs. On a hard rate limit, the process stops adding requests and can be resumed once the quota resets. To optimize requests, use `--skip-root` or `--skip-readme` for an initial probe. Only retry transient failures with `--retry-failed`. Re-run `github-join` after **each** batch, before beginning a **new** inference store.

**Important:** Do not change an input CSV while an inference store is in progress. V3 fingerprints the complete source file, and will reject changed inputs for that store. Store each enrichment snapshot and its results separately.

If you skip the local stage, substitute `$BASE/unique.csv` for `$BASE/with_local.csv` everywhere. If you skip GitHub, substitute `$BASE/with_local.csv` for `$BASE/enriched.csv` everywhere.

### Stage 3 — Blind human labels and supervised model (strongly recommended)

```bash
python3 repository_classifier/classify_v2.py sample \
  --input "$BASE/enriched.csv" --output "$BASE/annotation_blind.csv" \
  --size 1000 --seed 42
```

Have the team independently review a representative subset, follow `repository_classifier/v2_docs/TAXONOMY.md` and `ANNOTATION_GUIDE.md`, and fill in the reviewer/adjudication columns. **Never fill the adjudicated labels with model predictions.** For rare categories, collect more reviewed examples. The fully labeled file must retain the evidence columns.

```bash
python3 repository_classifier/classify_v2.py annotations \
  --input "$BASE/annotation_blind.csv" --output "$BASE/annotation_audit.json"
python3 repository_classifier/classify_v2.py train \
  --input "$BASE/annotation_blind.csv" --output-dir "$BASE/trained" --min-precision 0.90
```

The training command correctly refuses to train with no/insufficient verified labels. It benchmarks calibrated logistic regression and SVM, selects a threshold from validation data and reports results on a held-out test split. It is **not** guaranteed to achieve 90% precision just because the target is passed.

### Stage 4 — Seed predictions for ALL repositories

Choose **a new store** for each input snapshot/model combination. With trained model:

```bash
python3 repository_classifier/classify_v3.py seed \
  --input "$BASE/enriched.csv" \
  --store "$BASE/predictions_ml.sqlite" \
  --model "$BASE/trained/classifier_v2.joblib" \
  --checkpoint-every 200 --batch-size 512
```

Without human labels yet, create a useful *unvalidated baseline*:

```bash
python3 repository_classifier/classify_v3.py seed \
  --input "$BASE/enriched.csv" \
  --store "$BASE/predictions_unvalidated.sqlite"
```

Use the store path you chose in subsequent commands. The seed stage is safe to resume by repeating the same command. A suggestion in the output is not ground truth.

### Stage 5 — Local LLM fallback (resumable, no 282K all-at-once requirement)

Make sure `ollama list` shows `gpt-oss:20b`; start `ollama serve` if the service is not already running. Run in small batches first:

```bash
python3 repository_classifier/classify_v3.py llm \
  --input "$BASE/enriched.csv" \
  --store "$BASE/predictions_ml.sqlite" \
  --model gpt-oss:20b --max-calls 500 \
  --checkpoint-every 1
```

**Re-run the exact same command** for the next 500 unresolved repositories. It skips previously completed calls and automatically classified ML results. It does **not** silently promote unverified Ollama confidence to calibrated accuracy. If the API failed, fix Ollama and add `--retry-failed`; errors are separately recorded. `--allow-name-only` enables speculative judgments on name-only repos; those are **always review-required** and should generally be avoided for research reporting.

To monitor and export:

```bash
python3 repository_classifier/classify_v3.py status \
  --store "$BASE/predictions_ml.sqlite"
python3 repository_classifier/classify_v3.py export \
  --store "$BASE/predictions_ml.sqlite" \
  --output "$BASE/predictions_ml.csv"
```

### Stage 6 — Real evaluation and research audit

Train/validation/test assignments, and human review evidence, must be retained. Use:

```bash
python3 repository_classifier/classify_v2.py evaluate \
  --store "$BASE/predictions_ml.sqlite" \
  --ground-truth "$BASE/annotation_blind.csv" \
  --split-assignments "$BASE/trained/split_assignments.csv" \
  --subset test --output "$BASE/evaluation_test.json"
python3 repository_classifier/classify_v2.py active-sample \
  --input "$BASE/enriched.csv" \
  --store "$BASE/predictions_ml.sqlite" \
  --output "$BASE/active_review_sample.csv" --size 300
```

The test set must remain untouched during tuning. Do **not** report an apparent 100% coverage from supplying forced guesses. Report **processed** / **automatically classified on validated evidence** / **suggestions requiring review** / **unknown** separately; calculate precision/recall/F1 against independent human labels.

## Honest scope and known limits

- The current V3 package does not include 44 GB of GitSkills data, a trained model or fabricated human labels. Your existing dataset is used locally.
- The classifier can always **record every repository**, but its primary purpose cannot always be inferred. Inaccessible/renamed/deleted repos and missing descriptions may require `unknown`.
- A high volume of GitHub requests may be constrained by rate limits, inaccessible repos, and repository changes over time (temporal bias).
- The source GitSkills file-hash data is not proof of copy direction, and one `SKILL.md` file does not make an entire repo an agent-skill collection.
- LLM confidence is self-reported, not calibrated; human validation is essential for publishable results.
- The V3 tests mock GitHub/Ollama. Live service/API and the user's 44 GB DB need to be exercised **on the user's computer**.

## Developer troubleshooting

- `missing classify.py`: This full-source ZIP includes it in `repository_classifier/`.
- `--model` file absent: perform human annotation/train first, or run unvalidated seed without `--model`.
- `checkpoint belongs to different input/model`: the CSV was changed; use a new SQLite store or restore the exact input. Do not manually alter the stored fingerprint.
- `GitHub API quota reached`: let the quota reset and run `github-fetch` again with the same SQLite cache.
- `Ollama inference failed`: inspect `ollama ps` and the service, then re-run `llm --retry-failed`.
- `unknown` is high: inspect evidence missingness using `classify_v2.py audit`; prioritize targeted enrichment rather than simply raising the LLM confidence number.
