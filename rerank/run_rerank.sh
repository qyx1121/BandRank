#!/usr/bin/env bash
set -euo pipefail

export FORCE_QWENVL_VIDEO_READER="decord"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

MODEL="${RERANKER_MODEL:-outputs/bandrank_multivent/final}"
BASE_MODEL="${RERANKER_BASE_MODEL:-}"

VIDEO2QUERIES="${RERANKER_VIDEO2QUERIES:-data/videos2queriesranking_top100.json}"
QUERY_MAPPING="${RERANKER_QUERY_MAPPING:-data/multivent_2_test_queries.csv}"
VIDEO_DIR="${RERANKER_VIDEO_DIR:-data/multivent_2_test_videos}"
OUTPUT_DIR="${RERANKER_OUTPUT_DIR:-outputs/reranking/top100}"
RESULT_DIR="${RERANKER_RESULT_DIR:-$OUTPUT_DIR/results}"
LOG_DIR="${RERANKER_LOG_DIR:-$OUTPUT_DIR/logs}"

FPS="${RERANKER_FPS:-2.0}"
MAX_FRAMES="${RERANKER_MAX_FRAMES:-32}"
INSTRUCTION="${RERANKER_INSTRUCTION:-Given a search query, retrieve relevant candidates that answer the query.}"

case "$VIDEO2QUERIES" in /*) ;; *) VIDEO2QUERIES="$REPO_ROOT/$VIDEO2QUERIES" ;; esac
case "$OUTPUT_DIR" in /*) ;; *) OUTPUT_DIR="$REPO_ROOT/$OUTPUT_DIR" ;; esac
case "$RESULT_DIR" in /*) ;; *) RESULT_DIR="$REPO_ROOT/$RESULT_DIR" ;; esac
case "$LOG_DIR" in /*) ;; *) LOG_DIR="$REPO_ROOT/$LOG_DIR" ;; esac

GPU_MEMORY="${RERANKER_GPU_MEMORY:-0.9}"
MAX_MODEL_LEN="${RERANKER_MAX_MODEL_LEN:-20000}"
GPU_IDS_RAW="${RERANKER_GPU_IDS:-0,1,2,3,4,5,6,7}"
GPU_IDS_RAW="${GPU_IDS_RAW// /}"
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_IDS_RAW"

if [ "${#GPU_ARRAY[@]}" -eq 0 ]; then
    echo "No GPUs configured. Set RERANKER_GPU_IDS." >&2
    exit 1
fi

SHARD_STARTS=()
SHARD_ENDS=()
SHARD_LOADS=()
TOTAL_VIDEOS=""
TOTAL_WORKLOAD=""
while IFS=$'\t' read -r kind first second third; do
    case "$kind" in
        total)    TOTAL_VIDEOS="$first" ;;
        workload) TOTAL_WORKLOAD="$first" ;;
        shard)
            SHARD_STARTS+=("$first")
            SHARD_ENDS+=("$second")
            SHARD_LOADS+=("$third")
            ;;
    esac
done < <(
    VIDEO2QUERIES="$VIDEO2QUERIES" QUERY_MAPPING="$QUERY_MAPPING" NUM_WORKERS="${#GPU_ARRAY[@]}" python - <<'PY'
import bisect
import csv
import json
import os
from pathlib import Path


def load_valid_query_ids(path_str: str):
    path = Path(path_str)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            delimiter = ","
        elif suffix == ".tsv":
            delimiter = "\t"
        else:
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",\t").delimiter
            except csv.Error:
                delimiter = "," if ("," in sample and "\t" not in sample) else "\t"
        reader = csv.reader(f, delimiter=delimiter)
        valid = set()
        first_row = True
        for row in reader:
            if not row:
                continue
            qid = row[0].strip()
            if not qid:
                continue
            if first_row and qid.lower() in {"query_id", "queryid"}:
                first_row = False
                continue
            first_row = False
            valid.add(qid)
        return valid


video2queries = json.loads(Path(os.environ["VIDEO2QUERIES"]).read_text(encoding="utf-8"))
ordered_items = list(video2queries.items())
total_videos = len(ordered_items)
num_workers = min(int(os.environ["NUM_WORKERS"]), total_videos) if total_videos else 0
valid_qids = load_valid_query_ids(os.environ.get("QUERY_MAPPING", ""))

workloads = [
    len(qids) if valid_qids is None else sum(1 for qid in qids if qid in valid_qids)
    for _, qids in ordered_items
]
prefix = [0]
for w in workloads:
    prefix.append(prefix[-1] + w)
total_workload = prefix[-1]

print(f"total\t{total_videos}")
print(f"workload\t{total_workload}")
if num_workers == 0:
    raise SystemExit

if total_workload <= 0:
    chunk = (total_videos + num_workers - 1) // num_workers
    for w_idx in range(num_workers):
        s, e = w_idx * chunk, min(total_videos, (w_idx + 1) * chunk)
        if s < total_videos:
            print(f"shard\t{s}\t{e}\t0")
    raise SystemExit

boundaries = [0]
for idx in range(1, num_workers):
    prev = boundaries[-1]
    max_cut = total_videos - (num_workers - idx)
    target = total_workload * idx / num_workers
    cand = min(bisect.bisect_left(prefix, target, lo=prev + 1, hi=max_cut + 1), max_cut)
    choices = [(abs(prefix[c] - target), c) for c in (cand - 1, cand) if prev < c <= max_cut]
    boundaries.append(min(choices)[1] if choices else prev + 1)
boundaries.append(total_videos)

for s, e in zip(boundaries, boundaries[1:]):
    print(f"shard\t{s}\t{e}\t{prefix[e] - prefix[s]}")
PY
)

if [ -z "$TOTAL_VIDEOS" ] || [ "$TOTAL_VIDEOS" -le 0 ]; then
    echo "No videos found in $VIDEO2QUERIES." >&2
    exit 1
fi

mkdir -p "$RESULT_DIR" "$LOG_DIR"
NUM_WORKERS="${#SHARD_STARTS[@]}"
echo "Launching $NUM_WORKERS GPU workers over $TOTAL_VIDEOS videos (pairs=${TOTAL_WORKLOAD:-0})"

pids=()
labels=()
logs=()
for worker_idx in "${!SHARD_STARTS[@]}"; do
    start="${SHARD_STARTS[$worker_idx]}"
    end="${SHARD_ENDS[$worker_idx]}"
    gpu_id="${GPU_ARRAY[$worker_idx]}"
    log_file="$LOG_DIR/gpu_${gpu_id}_${start}_${end}.log"

    extra_args=()
    if [ -n "$BASE_MODEL" ]; then
        extra_args+=(--base-model "$BASE_MODEL")
    fi

    (
        CUDA_VISIBLE_DEVICES="$gpu_id" python rerank/eval_rerank.py \
            --model "$MODEL" \
            "${extra_args[@]}" \
            --video2queries "$VIDEO2QUERIES" \
            --query-mapping "$QUERY_MAPPING" \
            --video-dir "$VIDEO_DIR" \
            --output-dir "$RESULT_DIR" \
            --instruction "$INSTRUCTION" \
            --fps "$FPS" \
            --max-frames "$MAX_FRAMES" \
            --gpu-memory "$GPU_MEMORY" \
            --tensor-parallel 1 \
            --max-model-len "$MAX_MODEL_LEN" \
            --id-start "$start" \
            --id-end "$end"
    ) >"$log_file" 2>&1 &

    pids+=("$!")
    labels+=("gpu=$gpu_id shard=[$start,$end)")
    logs+=("$log_file")
done

failed=0
for idx in "${!pids[@]}"; do
    if ! wait "${pids[$idx]}"; then
        echo "Worker failed: ${labels[$idx]} (log: ${logs[$idx]})" >&2
        failed=1
    else
        echo "Worker finished: ${labels[$idx]}"
    fi
done

exit "$failed"
