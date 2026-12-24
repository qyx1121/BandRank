#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

RERANK_DIR="${RERANK_DIR:-outputs/reranking_trec}"
QRELS_DIR="${QRELS_DIR:-data/trec}"
EXTRA_RUNS="${EXTRA_RUNS:-}"
BASELINE="${BASELINE:-bm25}"

python eval/evaluate_trec.py \
    --qrels "$QRELS_DIR/2019qrels-pass.txt" "$QRELS_DIR/2020qrels-pass.txt" \
    --bm25-run "data/trec/bm25_test2019_top100.json" "data/trec/bm25_test2020_top100.json" \
    --rerank-run "$RERANK_DIR/rerank_test2019.json" "$RERANK_DIR/rerank_test2020.json"

RUN_ARGS=(
    --run "bm25=data/trec/bm25_test{year}_top100.judged.json"
    --run "bandrank=$RERANK_DIR/rerank_test{year}.json"
)
if [ -n "$EXTRA_RUNS" ]; then
    for kv in $EXTRA_RUNS; do
        RUN_ARGS+=(--run "$kv")
    done
fi

python eval/calibration_eval_trec.py \
    --qrels "2019=$QRELS_DIR/2019qrels-pass.txt" "2020=$QRELS_DIR/2020qrels-pass.txt" \
    --pool 'data/trec/bm25_test{year}_top100.judged.json' \
    "${RUN_ARGS[@]}" \
    --baseline "$BASELINE"
