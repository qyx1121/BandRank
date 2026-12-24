#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

MODEL="${RERANKER_MODEL:-outputs/bandrank_trec/final}"
COLLECTION="${COLLECTION:-/path/to/collection.tsv}"
BM25_TPL="${BM25_TPL:-data/trec/bm25_test{year}_top100.judged.json}"
OUTPUT_DIR="${RERANKER_OUTPUT_DIR:-outputs/reranking_trec}"

if [ ! -f "$COLLECTION" ]; then
    echo "MS MARCO collection.tsv not found: $COLLECTION (set COLLECTION=...)" >&2
    exit 1
fi
mkdir -p "$OUTPUT_DIR"

for YEAR in 2019 2020; do
    echo "=== Scoring TREC DL$YEAR"
    python rerank/rerank_trec_txt.py \
        --bm25-run "${BM25_TPL//\{year\}/$YEAR}" \
        --queries "data/trec/msmarco-test${YEAR}-queries.tsv.gz" \
        --collection "$COLLECTION" \
        --model "$MODEL" \
        --output "$OUTPUT_DIR/rerank_test${YEAR}.json"
done
