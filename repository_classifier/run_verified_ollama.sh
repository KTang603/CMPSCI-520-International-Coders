#!/usr/bin/env bash
# Run actual Ollama classification, with resumable SQLite checkpoints.
# Run from any directory: bash repository_classifier/run_verified_ollama.sh
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
DIR="RQ1/results/classification/v31"
mkdir -p "$DIR"
SRC="${SOURCE_CSV:-RQ1/results/classification/repositories.csv}"
INPUT="${INPUT_CSV:-$DIR/repositories_unique.csv}"
STORE="${LLM_STORE:-$DIR/llm_required.sqlite}"
MODEL="${OLLAMA_MODEL:-gpt-oss:20b}"
CALLS="${LLM_CALLS:-20}"
SCOPE="${LLM_SCOPE:-all}"
PYTHON="${PYTHON_BIN:-python3}"
if [[ ! -f "$INPUT" ]]; then
  if [[ ! -f "$SRC" ]]; then
    echo "ERROR: neither $INPUT nor $SRC exists. Set INPUT_CSV to your deduplicated/enriched input." >&2
    exit 1
  fi
  "$PYTHON" repository_classifier/classify_v2.py dedupe --input "$SRC" --output "$INPUT"
fi
"$PYTHON" repository_classifier/classify_v3.py run-with-llm \
  --input "$INPUT" --store "$STORE" \
  --ollama-model "$MODEL" --scope "$SCOPE" \
  --max-calls "$CALLS" --checkpoint-every 1 "$@"
"$PYTHON" repository_classifier/classify_v3.py status --store "$STORE"
echo "Ollama request history persisted in $STORE"
