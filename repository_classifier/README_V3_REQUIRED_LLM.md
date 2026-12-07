# GitSkills V3.1: GUARANTEED Ollama Execution

The previous V2 full-run reports said **0 LLM calls** because those runs used a *rules-only baseline*.
V3 also offers separate `seed` and `llm` steps; running `seed` alone is **not LLM classification**.

**Use the new `run-with-llm` command instead.** It checks the local Ollama model *before* producing baseline output, seeds or resumes existing predictions, sends actual `/api/generate` requests, prints completed counts, and raises an error if no successful inference is recorded. It cannot guarantee a correct category for a repository with insufficient evidence; `unknown` remains valid.

## Install

Unzip the full-source package in the GitSkills project root on your Mac. It includes original `classify.py` and V2/V3 files. Install dependencies in your existing virtual environment:

```bash
cd ~/Documents/Masters/CS520/CMPSCI-520-International-Coders
source .venv/bin/activate
python3 -m pip install -r repository_classifier/requirements-v2.txt
python3 -m unittest discover -s repository_classifier/tests -p 'test_v*.py' -v
ollama list
```

Install `gpt-oss:20b` via `ollama pull gpt-oss:20b` if not installed. `ollama serve` should be running (if `ollama list` works, it is probably already running).

## 1. Deduplicate your full repository metadata

```bash
mkdir -p RQ1/results/classification/v31
python3 repository_classifier/classify_v2.py dedupe \
  --input RQ1/results/classification/repositories.csv \
  --output RQ1/results/classification/v31/repositories_unique.csv
```

You may substitute a **fully enriched deduplicated CSV** instead for better evidence (see `README_V3.md`). The LLM uses actual fields: description, topics, README, root files, skill text and paths, where available.

## 2. PROVE actual local Ollama calls on 20 repositories

```bash
python3 repository_classifier/classify_v3.py run-with-llm \
  --input RQ1/results/classification/v31/repositories_unique.csv \
  --store RQ1/results/classification/v31/llm_required.sqlite \
  --ollama-model gpt-oss:20b \
  --scope all --max-calls 20 --checkpoint-every 1
```

**`--scope all` sends the repository to Ollama even when a rule might classify it or when only the repository name is available.** With insufficient metadata, the *correct* category may be `unknown`, and any non-unknown result still needs independent review.

A successful run must print `newly_completed_this_command > 0` in `required_llm_verification`, plus `VERIFIED: ... new successful real Ollama responses`. If all requests fail, it exits with a failure instead of reporting a successful run. `--max-calls` is the number of requests **per command**, not a global cap. Each successful result is checkpointed independently and never repeated unnecessarily.

## 3. Continue on the entire dataset

Use **the same exact input and store** and increase the per-invocation budget:

```bash
python3 repository_classifier/classify_v3.py run-with-llm \
  --input RQ1/results/classification/v31/repositories_unique.csv \
  --store RQ1/results/classification/v31/llm_required.sqlite \
  --ollama-model gpt-oss:20b \
  --scope all --max-calls 282191 --checkpoint-every 1
```

This can require **hundreds of thousands of local LLM requests and many days**. Do not change the input CSV, model name, or SQLite store during a run. Interrupt with Ctrl+C and rerun the same command to resume. All results are stored and indexed in SQLite as they complete.

To reduce LLM requests, select `--scope unresolved` instead; that will skip validated ML results and avoid no-evidence/name-only repositories. To run a validated supervised ML stage first, pass `--trained-model PATH` after a real labeled set has been collected/trained. `--scope all` is intentionally the more costly mode.

## 4. Monitor and export

```bash
python3 repository_classifier/classify_v3.py status \
  --store RQ1/results/classification/v31/llm_required.sqlite
python3 repository_classifier/classify_v3.py export \
  --store RQ1/results/classification/v31/llm_required.sqlite \
  --output RQ1/results/classification/v31/llm_required.csv
```

`status` reports `llm_attempts_by_status` including `completed` and `failed`; actual model-generated `method=llm_unvalidated` will appear in the method counts. A CSV with only baseline `rules_unvalidated` and `abstained` is **NOT** an LLM run.

If requests failed due to a temporarily unavailable Ollama service, restart it and rerun with `--retry-failed` to re-attempt failed repositories. If the model name changes, use a **new SQLite store** to keep experiments reproducible.

## Transparency / research validity

- All repository IDs receive a processing record, not necessarily a justified category.
- An LLM calling each repository does **not** create ground truth or establish accuracy.
- A correct system returns `unknown` for a repository whose identity or purpose cannot be supported.
- Accuracy, precision, recall, macro-F1, and coverage require independent human-reviewed labels. See V3 documentation.
- This code was tested using mock responses and a simulated local Ollama HTTP endpoint in the development environment; **the actual `gpt-oss:20b` model must run on your Mac**.

### One-command alternative (macOS/Linux)

```bash
# Actual first 20 Ollama calls + status (the model must be installed/running):
bash repository_classifier/run_verified_ollama.sh

# Continue using the same checkpoint store, requesting all remaining rows:
LLM_CALLS=282191 bash repository_classifier/run_verified_ollama.sh
```

For richer repository evidence use `INPUT_CSV=path/to/enriched_deduplicated.csv` and a **different** `LLM_STORE=path/to/new_store.sqlite`; switching the input mid-run is rejected. For lower computational cost choose `LLM_SCOPE=unresolved`, though that will not send every repository to the LLM.
