#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

PRED_DIR="${PRED_DIR:-outputs/reranking/top100/results}"
FIRST_STAGE="${FIRST_STAGE:-data/first_stage_results/ranking_top100.json}"
QRELS="${QRELS:-data/multivent_2_test_qrels.txt}"
RERANK_DEPTH="${RERANK_DEPTH:-100}"
OUTPUT_DEPTH="${OUTPUT_DEPTH:-100}"
KS="${KS:-1,5,10,20,50,100}"
CALIB_JSON="${CALIB_JSON:-${PRED_DIR%/}/calib_metrics.json}"

EXTRA_RUNS="${EXTRA_RUNS:-}"
BASELINE="${BASELINE:-}"

python eval/evaluate.py \
    --pred-dir "$PRED_DIR" \
    --first-stage "$FIRST_STAGE" \
    --qrels "$QRELS" \
    --rerank-depth "$RERANK_DEPTH" \
    --output-depth "$OUTPUT_DEPTH" \
    --ks "$KS"

RUN_ARGS=(--run "bandrank=$PRED_DIR")
if [ -n "$EXTRA_RUNS" ]; then
    for kv in $EXTRA_RUNS; do
        RUN_ARGS+=(--run "$kv")
    done
fi
BASELINE_ARGS=()
if [ -n "$BASELINE" ]; then
    BASELINE_ARGS+=(--baseline "$BASELINE")
fi

python eval/calib_eval.py \
    "${RUN_ARGS[@]}" \
    "${BASELINE_ARGS[@]}" \
    --first-stage "$FIRST_STAGE" \
    --qrels "$QRELS" \
    --rerank-depth "$RERANK_DEPTH" \
    --output-depth "$OUTPUT_DEPTH" \
    --score-field "${SCORE_FIELD:-score}" \
    --output-json "$CALIB_JSON"
