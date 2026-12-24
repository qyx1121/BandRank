#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
RANK_LIST="${RANK_LIST:-data/mmdocir/rank_list_mmdocir_train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/bandrank_mmdocir}"

if [ ! -f "$RANK_LIST" ]; then
    echo "Rank-list data not found: $RANK_LIST" >&2
    exit 1
fi
mkdir -p "$OUTPUT_DIR"

NPROC="${NPROC:-8}"
LIST_SIZE="${LIST_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-1e-5}"
MAX_PIXELS="${MAX_PIXELS:-786432}"
MIN_PIXELS="${MIN_PIXELS:-4096}"

LAMBDA_LISTMLE="${LAMBDA_LISTMLE:-1.0}"
LAMBDA_ANCHOR="${LAMBDA_ANCHOR:-1.0}"
TAU_LISTMLE="${TAU_LISTMLE:-1.0}"
ANCHOR_BOUNDARIES="${ANCHOR_BOUNDARIES:-0.4,0.6,0.8}"
ANCHOR_BETA="${ANCHOR_BETA:-1.0}"
EVAL_RATIO="${EVAL_RATIO:-0}"

LOGGING_STEPS="${LOGGING_STEPS:-10}"
REPORT_TO="${REPORT_TO:-tensorboard}"
SAVE_STRATEGY="${SAVE_STRATEGY:-epoch}"
SAVE_STEPS="${SAVE_STEPS:-200}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-$((EPOCHS + 1))}"

EXTRA_FLAGS=""
if [ "${MERGE:-0}" = "1" ]; then
    EXTRA_FLAGS="--merge_and_save"
fi

export TOKENIZERS_PARALLELISM=false

torchrun --nproc_per_node="$NPROC" \
    train/train_reranker.py \
    --model_name_or_path "$MODEL" \
    --rank_list_jsonl "$RANK_LIST" \
    --list_size "$LIST_SIZE" \
    --lambda_listmle "$LAMBDA_LISTMLE" \
    --lambda_anchor "$LAMBDA_ANCHOR" \
    --tau_listmle "$TAU_LISTMLE" \
    --anchor_boundaries "$ANCHOR_BOUNDARIES" \
    --anchor_beta "$ANCHOR_BETA" \
    --output_dir "$OUTPUT_DIR" \
    --use_lora \
    --eval_ratio "$EVAL_RATIO" \
    --per_device_train_batch_size "$LIST_SIZE" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --num_train_epochs "$EPOCHS" \
    --learning_rate "$LR" \
    --logging_steps "$LOGGING_STEPS" \
    --report_to "$REPORT_TO" \
    --save_strategy "$SAVE_STRATEGY" \
    --gradient_checkpointing True \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit "$SAVE_TOTAL_LIMIT" \
    --max_pixels "$MAX_PIXELS" \
    --min_pixels "$MIN_PIXELS" \
    --bf16 \
    $EXTRA_FLAGS

echo "Training finished. Adapter saved to: $OUTPUT_DIR/final"
if [ "${MERGE:-0}" = "1" ]; then
    echo "Merged checkpoint saved to: $OUTPUT_DIR/merged"
fi
