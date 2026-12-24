#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

MODEL="${RERANKER_MODEL:-outputs/bandrank_mmdocir/final}"
PAGES_PARQUET="${PAGES_PARQUET:-data/mmdocir/MMDocIR_pages.parquet}"
OUTPUT_DIR="${RERANKER_OUTPUT_DIR:-outputs/reranking_mmdocir}"
POOLS="${POOLS:-dse_phi3 colqwen}"

if [ ! -f "$PAGES_PARQUET" ]; then
    echo "MMDocIR_pages.parquet not found: $PAGES_PARQUET (set PAGES_PARQUET=...)" >&2
    exit 1
fi
mkdir -p "$OUTPUT_DIR"

for POOL in $POOLS; do
    FS_PKL="data/mmdocir/first_stage_eval_top20_${POOL}.pkl"
    OUT="$OUTPUT_DIR/${POOL}.jsonl"
    echo "=== Scoring MMDocIR pool: $POOL"
    python rerank/eval_rerank_mmdocir.py \
        --model_path "$MODEL" \
        --first_stage_file "$FS_PKL" \
        --pages_parquet "$PAGES_PARQUET" \
        --output_file "$OUT"
done
