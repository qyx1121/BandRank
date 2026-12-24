#!/usr/bin/env python3
"""
MultiVENT 2.0 video reranking worker (vLLM backend).

Scores (query, video) pairs as sigmoid(logit("yes") - logit("no")) at the
final prompt position using the exact training chat template.
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

try:
    import torchcodec  # noqa: F401
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
from train_reranker import DEFAULT_INSTRUCTION, RerankerFormatter  # noqa: E402

DEFAULT_FPS = 2.0
DEFAULT_MAX_FRAMES = 32


def parse_args():
    parser = argparse.ArgumentParser(description="Score MultiVENT 2.0 candidate videos with vLLM.")
    parser.add_argument("--model", required=True, help="LoRA adapter dir or merged checkpoint dir.")
    parser.add_argument("--base-model", default=None, help="Optional base model override for LoRA adapters.")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--video2queries", required=True)
    parser.add_argument("--query-mapping", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--output-dir", default="outputs/reranking/results")
    parser.add_argument("--id-start", type=int, default=None)
    parser.add_argument("--id-end", type=int, default=None)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--gpu-memory", type=float, default=0.9)
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=20000)
    return parser.parse_args()


def video_id_to_path(video_id: str, video_dir: str) -> str:
    shard = str((int(video_id) // 100) + 1).zfill(6)
    return os.path.join(video_dir, shard, f"{video_id}.mp4")


def load_query_mapping(path: str) -> Dict[str, str]:
    query2text: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        suffix = os.path.splitext(path)[1].lower()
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
        first_row = True
        for row in reader:
            if len(row) < 2:
                continue
            qid = row[0].strip()
            qtext = delimiter.join(row[1:]).strip()
            if not qid or not qtext:
                continue
            if first_row and qid.lower() in {"query_id", "queryid"} and qtext.lower() in {"query", "query_text", "text"}:
                first_row = False
                continue
            first_row = False
            query2text[qid] = qtext
    return query2text


def resolve_model_paths(model_path: str, base_model_override: Optional[str] = None):
    adapter_cfg_path = os.path.join(model_path, "adapter_config.json")
    if not os.path.isfile(adapter_cfg_path):
        name = os.path.basename(os.path.normpath(model_path)).replace("/", "-")
        return model_path, None, name

    with open(adapter_cfg_path, encoding="utf-8") as f:
        adapter_cfg = json.load(f)
    base_model = base_model_override or adapter_cfg.get("base_model_name_or_path")
    if not base_model:
        raise ValueError(f"Missing base_model_name_or_path in {adapter_cfg_path}; pass --base-model.")
    if base_model.startswith(("/", "./", "../")) and not os.path.isdir(base_model):
        raise FileNotFoundError(f"Local base model directory not found: {base_model}. Pass --base-model.")

    adapter_name = os.path.basename(os.path.normpath(model_path))
    run_name = os.path.basename(os.path.dirname(os.path.normpath(model_path)))
    display_name = f"{run_name}-lora-{adapter_name}".replace("/", "-")
    return base_model, model_path, display_name


class ConsolidatedResultWriter:
    def __init__(self, output_dir: str, base_name: str, checkpoint_every: int = 200):
        self.jsonl_path = os.path.join(output_dir, base_name + ".jsonl")
        self.json_path = os.path.join(output_dir, base_name + ".json")
        self.checkpoint_every = checkpoint_every
        self.records = {}
        if os.path.exists(self.json_path):
            try:
                with open(self.json_path, encoding="utf-8") as f:
                    self.records = json.load(f)
            except (json.JSONDecodeError, OSError):
                self.records = {}
        if not self.records and os.path.exists(self.jsonl_path):
            with open(self.jsonl_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.records.update(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        self._fh = open(self.jsonl_path, "a", encoding="utf-8")

    def done_keys(self):
        return set(self.records.keys())

    def add(self, key: str, record: dict):
        self.records[key] = record
        self._fh.write(json.dumps({key: record}, ensure_ascii=False) + "\n")
        self._fh.flush()
        if len(self.records) % self.checkpoint_every == 0:
            self.checkpoint()

    def checkpoint(self):
        tmp = self.json_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False)
        os.replace(tmp, self.json_path)

    def close(self):
        self.checkpoint()
        self._fh.close()


class RerankerScorer:
    def __init__(
        self,
        model_path: str,
        cache_dir: Optional[str] = None,
        gpu_memory_utilization: float = 0.9,
        tensor_parallel_size: int = 1,
        max_model_len: Optional[int] = 20000,
        instruction: str = DEFAULT_INSTRUCTION,
        base_model_override: Optional[str] = None,
    ):
        from transformers import AutoProcessor, AutoTokenizer
        from vllm import LLM, SamplingParams

        self._SamplingParams = SamplingParams
        self.formatter = RerankerFormatter(default_instruction=instruction)

        base_model, adapter_path, _ = resolve_model_paths(model_path, base_model_override)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir)
        self.processor = AutoProcessor.from_pretrained(base_model, cache_dir=cache_dir)

        lora_kwargs = {}
        if adapter_path is not None:
            from vllm.lora.request import LoRARequest
            with open(os.path.join(adapter_path, "adapter_config.json"), encoding="utf-8") as f:
                adapter_cfg = json.load(f)
            max_lora_rank = max(
                [int(adapter_cfg.get("r", 16))]
                + [int(v) for v in (adapter_cfg.get("rank_pattern") or {}).values()]
            )
            lora_kwargs = {"enable_lora": True, "max_loras": 1, "max_lora_rank": max_lora_rank}
            self.lora_request = LoRARequest(lora_name="reranker", lora_int_id=1, lora_path=adapter_path)
        else:
            self.lora_request = None

        self.llm = LLM(
            model=base_model,
            limit_mm_per_prompt={"video": 1},
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            trust_remote_code=True,
            enable_prefix_caching=True,
            max_logprobs=self.tokenizer.vocab_size,
            max_model_len=max_model_len,
            **lora_kwargs,
        )

        vocab = self.tokenizer.get_vocab()
        self.yes_id = vocab.get("yes") or self.tokenizer.encode("yes", add_special_tokens=False)[0]
        self.no_id = vocab.get("no") or self.tokenizer.encode("no", add_special_tokens=False)[0]

    def score_batch(
        self,
        queries: List[str],
        video_paths: List[str],
        fps: float = DEFAULT_FPS,
        max_frames: int = DEFAULT_MAX_FRAMES,
    ) -> List[Dict[str, float]]:
        from qwen_vl_utils import process_vision_info

        llm_inputs = []
        for query, video_path in zip(queries, video_paths):
            messages = self.formatter.format_mm_instruction(
                query_text=query,
                doc_video=video_path,
                fps=fps,
                max_frames=max_frames,
            )
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                messages,
                image_patch_size=16,
                return_video_kwargs=True,
                return_video_metadata=True,
            )
            mm_data = {}
            if image_inputs is not None:
                mm_data["image"] = image_inputs
            if video_inputs is not None:
                mm_data["video"] = video_inputs

            llm_inputs.append({
                "prompt": text,
                "multi_modal_data": mm_data,
                "mm_processor_kwargs": video_kwargs,
            })

        sampling_params = self._SamplingParams(
            max_tokens=1,
            temperature=0.0,
            top_p=1.0,
            logprobs=512,
            allowed_token_ids=[self.yes_id, self.no_id],
        )
        outputs = self.llm.generate(
            llm_inputs, sampling_params=sampling_params, lora_request=self.lora_request
        )

        scores = []
        for out in outputs:
            pos0 = out.outputs[0].logprobs[0]
            lp_yes = pos0[self.yes_id].logprob if self.yes_id in pos0 else None
            lp_no = pos0[self.no_id].logprob if self.no_id in pos0 else None
            if lp_yes is None or lp_no is None:
                scores.append({"logit_delta": 0.0, "p_yes": 0.0})
                continue
            delta = float(lp_yes - lp_no)
            scores.append({"logit_delta": delta, "p_yes": 1.0 / (1.0 + math.exp(-delta))})
        return scores


def main():
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.video2queries, encoding="utf-8") as f:
        video2query = json.load(f)
    query2text = load_query_mapping(args.query_mapping)

    all_videos = list(video2query.keys())
    batch_videos = (
        all_videos[args.id_start : args.id_end]
        if (args.id_start is not None and args.id_end is not None)
        else all_videos
    )

    model_name = resolve_model_paths(args.model, args.base_model)[2]
    base_name = f"reranker_reranking_results_with_{model_name}.shard_{args.id_start}_{args.id_end}"

    writer = ConsolidatedResultWriter(args.output_dir, base_name)
    missing_videos = [v for v in batch_videos if v not in writer.done_keys()]
    if not missing_videos:
        print("All videos in shard already scored.")
        writer.close()
        return

    print(f"Scoring {len(missing_videos)}/{len(batch_videos)} videos (shard {args.id_start}-{args.id_end})")
    scorer = RerankerScorer(
        model_path=args.model,
        cache_dir=args.cache_dir,
        gpu_memory_utilization=args.gpu_memory,
        tensor_parallel_size=args.tensor_parallel,
        max_model_len=args.max_model_len,
        instruction=args.instruction,
        base_model_override=args.base_model,
    )

    failed_suffix = f"_{args.id_start}_{args.id_end}" if args.id_start is not None else ""
    failed_log = os.path.join(args.output_dir, f"failed{failed_suffix}.jsonl")

    for video_id in tqdm(missing_videos, desc="Scoring"):
        try:
            video_path = video_id_to_path(video_id, args.video_dir)
            if not os.path.exists(video_path):
                continue
            valid_qids = [qid for qid in video2query[video_id] if qid in query2text]
            if not valid_qids:
                continue
            queries = [query2text[qid] for qid in valid_qids]
            scores = scorer.score_batch(
                queries, [video_path] * len(queries), fps=args.fps, max_frames=args.max_frames
            )
            writer.add(video_id, {qid: {"score": sc["p_yes"]} for qid, sc in zip(valid_qids, scores)})
        except Exception as e:
            with open(failed_log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"video_id": video_id, "error": str(e)}) + "\n")

    writer.close()


if __name__ == "__main__":
    main()
