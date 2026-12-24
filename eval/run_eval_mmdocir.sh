#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

RERANK_DIR="${RERANK_DIR:-outputs/reranking_mmdocir}"
POOLS="${POOLS:-dse_phi3 colqwen}"
EXTRA_RUNS="${EXTRA_RUNS:-}"
BASELINE="${BASELINE:-first_stage}"

for POOL in $POOLS; do
    echo "=== MMDocIR pool: $POOL"
    RUN_ARGS=(--run "bandrank=$RERANK_DIR/${POOL}.jsonl")
    if [ -n "$EXTRA_RUNS" ]; then
        for kv in $EXTRA_RUNS; do
            RUN_ARGS+=(--run "${kv//\{pool\}/$POOL}")
        done
    fi
    python eval/calibration_eval_mmdocir.py \
        --first-stage "data/mmdocir/first_stage_eval_top20_${POOL}.pkl" \
        "${RUN_ARGS[@]}" \
        --baseline "$BASELINE"
done
