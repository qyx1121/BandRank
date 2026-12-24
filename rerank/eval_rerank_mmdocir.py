#!/usr/bin/env python3
"""
MMDocIR page-level reranking and official Recall@1/3/5 evaluation.
"""

import argparse
import io
import json
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
from train_reranker import DEFAULT_INSTRUCTION, MIN_PIXELS, RerankerFormatter  # noqa: E402


def _precision(retrieved, ground_truth):
    return len(set(retrieved) & set(ground_truth)) / len(retrieved) if retrieved else 0.0


def _recall(retrieved, ground_truth):
    return len(set(retrieved) & set(ground_truth)) / len(ground_truth) if ground_truth else 0.0


def _ndcg(retrieved, ground_truth):
    ideal_dcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(retrieved), len(ground_truth))))
    dcg = sum(1.0 / np.log2(i + 2) for i in range(len(retrieved)) if retrieved[i] in ground_truth)
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def _average_precision(retrieved, ground_truth):
    tp, avg_prec = 0, 0.0
    for i, item in enumerate(retrieved):
        if item in ground_truth:
            tp += 1
            avg_prec += tp / (i + 1)
    return avg_prec / tp if tp else 0.0


def _mean_reciprocal_rank(retrieved, ground_truth):
    for i, item in enumerate(retrieved):
        if item in ground_truth:
            return 1.0 / (i + 1)
    return 0.0


def _top_k_indices(scores, k):
    indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [idx for idx, _ in indexed[:k]]


def evaluate_page(data_json, model_name="", topk=1, metric="recall"):
    """Official MMDocIR page-level evaluation across 10 domains + macro/micro averages."""
    domain_list = [
        "Research report / Introduction", "Administration/Industry file",
        "Tutorial/Workshop", "Academic paper", "Brochure",
        "Financial report", "Guidebook", "Government", "Laws", "News",
    ]
    base_metrics = {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "map": 0.0, "mrr": 0.0}
    total_score = base_metrics.copy()
    by_domain = {d: base_metrics.copy() for d in domain_list}
    count_by_domain = {d: 0 for d in domain_list}
    total_count = 0

    for qa in data_json:
        domain = qa["domain"]
        page_id = qa["page_id"]
        ranked = _top_k_indices(qa["scores_page"], topk)
        vals = {
            "precision": _precision(ranked, page_id),
            "recall": _recall(ranked, page_id),
            "ndcg": _ndcg(ranked, page_id),
            "map": _average_precision(ranked, page_id),
            "mrr": _mean_reciprocal_rank(ranked, page_id),
        }
        for m, v in vals.items():
            total_score[m] += v
            by_domain[domain][m] += v
        total_count += 1
        count_by_domain[domain] += 1

    scores_list = [
        (by_domain[d][metric] / count_by_domain[d] if count_by_domain[d] else 0.0)
        for d in domain_list
    ]
    scores_list.append(sum(scores_list) / len(scores_list))
    scores_list.append(total_score[metric] / max(total_count, 1))
    out_str = " & ".join(str(round(x * 100, 1)) for x in scores_list)
    result = f"K={topk}, METRIC={metric}, Retriever={model_name}, Results= {out_str}"
    print(result)
    return result


def parse_args():
    ap = argparse.ArgumentParser(description="MMDocIR pointwise reranker evaluation.")
    ap.add_argument("--model_path", required=True, help="LoRA adapter dir or merged checkpoint dir.")
    ap.add_argument("--base_model", default=None, help="Optional base model override for LoRA adapters.")
    ap.add_argument("--first_stage_file", required=True)
    ap.add_argument("--pages_parquet", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--min_pixels", type=int, default=MIN_PIXELS)
    ap.add_argument("--max_pixels", type=int, default=786432)
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--num_queries", type=int, default=None)
    ap.add_argument("--sample_size", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output_file", default=None)
    return ap.parse_args()


def _load_vl_backbone(model_path: str, device: str, attn: str):
    from transformers import Qwen3VLForConditionalGeneration
    try:
        return Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device,
            attn_implementation=attn,
            trust_remote_code=True,
        )
    except Exception:
        return Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )


def load_model(args):
    from peft import PeftModel
    from transformers import AutoProcessor

    adapter_cfg_path = os.path.join(args.model_path, "adapter_config.json")
    if os.path.isfile(adapter_cfg_path):
        with open(adapter_cfg_path, encoding="utf-8") as f:
            recorded_base = json.load(f).get("base_model_name_or_path")
        base_model = args.base_model or recorded_base or "Qwen/Qwen3-VL-8B-Instruct"
        processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
        base = _load_vl_backbone(base_model, args.device, args.attn)
        model = PeftModel.from_pretrained(base, args.model_path)
    else:
        processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
        model = _load_vl_backbone(args.model_path, args.device, args.attn)

    model.eval()
    processor.tokenizer.padding_side = "left"
    return model, processor


@torch.no_grad()
def score_pages(
    model,
    processor,
    formatter: RerankerFormatter,
    query: str,
    images: List[Image.Image],
    yes_id: int,
    no_id: int,
    batch_size: int,
    device: str,
) -> List[float]:
    from qwen_vl_utils import process_vision_info

    scores: List[float] = []
    for s in range(0, len(images), batch_size):
        chunk = images[s : s + batch_size]
        msgs_list = [
            formatter.format_mm_instruction(
                query_text=query, doc_image=img, instruction=DEFAULT_INSTRUCTION
            )
            for img in chunk
        ]
        imgs, _, _ = process_vision_info(msgs_list, image_patch_size=16, return_video_kwargs=True)
        texts = [
            processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in msgs_list
        ]
        inputs = processor(
            text=texts, images=imgs, padding=False, truncation=False,
            do_resize=False, do_sample_frames=False,
        )
        padded = processor.tokenizer.pad(
            {"input_ids": inputs.pop("input_ids")}, padding=True, return_tensors="pt"
        )
        inputs.update(padded)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        last = model(**inputs, logits_to_keep=1).logits[:, -1, :]
        scores.extend((last[:, yes_id] - last[:, no_id]).float().tolist())
    return scores


def build_official(item: Dict, top_k_global_indices: List[int], cand_scores: List[float]) -> Dict:
    start, end = item["start_idx"], item["end_idx"]
    n = end - start + 1
    scores_page = [-float("inf")] * n
    for i, g in enumerate(top_k_global_indices):
        local = g - start
        if 0 <= local < n and i < len(cand_scores):
            scores_page[local] = cand_scores[i]
    return {
        "domain": item["domain"],
        "page_id": item["page_id"],
        "layout_mapping": item["layout_mapping"],
        "scores_page": scores_page,
    }


def main():
    import pandas as pd

    args = parse_args()
    random.seed(args.seed)

    with open(args.first_stage_file, "rb") as f:
        first_stage = pickle.load(f)
    keys = sorted(first_stage.keys())
    if args.num_queries:
        keys = keys[: args.num_queries]
    elif args.sample_size > 0:
        random.shuffle(keys)
        keys = sorted(keys[: args.sample_size])

    pages_df = pd.read_parquet(args.pages_parquet, columns=["doc_name", "image_binary"])
    model, processor = load_model(args)
    vocab = processor.tokenizer.get_vocab()
    yes_id, no_id = vocab["yes"], vocab["no"]
    formatter = RerankerFormatter(min_pixels=args.min_pixels, max_pixels=args.max_pixels)

    rerank_official, first_official, dump = [], [], []
    for key in tqdm(keys, desc="Scoring MMDocIR"):
        item = first_stage[key]
        gidx = item["top_k_global_indices"]
        images = [
            Image.open(io.BytesIO(pages_df.iloc[g]["image_binary"])).convert("RGB")
            for g in gidx
        ]
        if len(images) < 2:
            continue

        scores = score_pages(
            model, processor, formatter, item["query"], images,
            yes_id, no_id, args.batch_size, args.device,
        )
        rerank_official.append(build_official(item, gidx, scores))
        n_cand = len(gidx)
        first_official.append(build_official(item, gidx, [float(n_cand - i) for i in range(n_cand)]))
        dump.append({
            "qid": key,
            "doc_name": item["doc_name"],
            "domain": item["domain"],
            "query": item["query"],
            "page_id": item["page_id"],
            "top_k_global_indices": gidx,
            "rerank_scores": scores,
            "ranked_indices": sorted(range(len(scores)), key=lambda i: -scores[i]),
        })

    print(f"\n{'=' * 80}\n[{len(rerank_official)} queries] MMDocIR page-level metrics")
    for name, res in (("First-Stage", first_official), ("Reranker", rerank_official)):
        print(f"\n[{name}]")
        for topk in (1, 3, 5):
            evaluate_page(res, model_name=name, topk=topk, metric="recall")
    print("=" * 80)

    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            for r in dump:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved per-query scores to: {args.output_file}")


if __name__ == "__main__":
    main()
