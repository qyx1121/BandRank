#!/usr/bin/env python3
"""
TREC DL passage reranking scorer for Qwen3 text checkpoints.

Outputs run JSON {qid: {pid: raw_logit_delta}} consumed by eval/evaluate_trec.py
and eval/calibration_eval_trec.py.
"""

import argparse
import gzip
import json
import logging
import sys
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "train"))
from train_reranker import DEFAULT_INSTRUCTION, SYSTEM_PROMPT_TEXT  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def load_queries(path: Path) -> dict:
    queries = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                queries[parts[0]] = parts[1]
    return queries


def fetch_collection_texts(collection: Path, needed_pids: set) -> dict:
    texts = {}
    with open(collection, encoding="utf-8") as f:
        for line in f:
            pid, _, text = line.rstrip("\n").partition("\t")
            if pid in needed_pids:
                texts[pid] = text
                if len(texts) == len(needed_pids):
                    break
    logger.info("Loaded %d/%d passages from %s", len(texts), len(needed_pids), collection)
    return texts


def load_items_from_bm25(bm25_run: Path, queries_path: Path, collection: Path, limit_queries: int = None):
    run = json.loads(bm25_run.read_text(encoding="utf-8"))
    queries = load_queries(queries_path)
    needed = {str(p) for docs in run.values() for p in docs}
    texts = fetch_collection_texts(collection, needed)

    items = []
    for qid, docs in run.items():
        qid = str(qid)
        if qid not in queries:
            continue
        pairs = [(str(pid), texts[str(pid)]) for pid in docs if str(pid) in texts]
        if pairs:
            items.append((qid, queries[qid], pairs))
        if limit_queries and len(items) >= limit_queries:
            break
    logger.info("Prepared %d queries for reranking (%s)", len(items), bm25_run)
    return items


def build_messages(query: str, doc_text: str, instruction: str) -> list:
    return [
        {"role": "system", "content": SYSTEM_PROMPT_TEXT},
        {
            "role": "user",
            "content": (
                "<Instruct>: " + (instruction or DEFAULT_INSTRUCTION)
                + "<Query>:" + query
                + "\n<Document>:" + doc_text
            ),
        },
    ]


def resolve_model_paths(model_path: str, base_model_override: str = None):
    adapter_config = Path(model_path) / "adapter_config.json"
    if not adapter_config.is_file():
        return model_path, None
    cfg = json.loads(adapter_config.read_text(encoding="utf-8"))
    base_model = base_model_override or cfg.get("base_model_name_or_path")
    if not base_model:
        raise ValueError(f"Missing base_model_name_or_path in {adapter_config}; pass --base-model.")
    return base_model, model_path


def load_scorer(base_model: str, adapter_path: str, attn: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.bfloat16, attn_implementation=attn, trust_remote_code=True
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        )

    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval().to(device)

    vocab = tokenizer.get_vocab()
    yes_id = vocab.get("yes") or tokenizer.encode("yes", add_special_tokens=False)[0]
    no_id = vocab.get("no") or tokenizer.encode("no", add_special_tokens=False)[0]
    return model, tokenizer, yes_id, no_id


def _truncate_preserving_tail(tokens: List[int], max_len: int, tail_len: int, special_ids: set) -> List[int]:
    if len(tokens) <= max_len:
        return tokens
    body, tail = tokens[:-tail_len], tokens[-tail_len:]
    budget = max(0, max_len - tail_len)
    keep_non_special = max(0, budget - sum(1 for t in body if t in special_ids))
    out, kept = [], 0
    for t in body:
        if t in special_ids:
            out.append(t)
        elif kept < keep_non_special:
            out.append(t)
            kept += 1
    return out + tail


@torch.no_grad()
def score_pairs(
    model,
    tokenizer,
    yes_id: int,
    no_id: int,
    pairs,
    instruction: str,
    batch_size: int,
    max_len: int,
    enable_thinking: bool,
):
    tail_text = "<|im_start|>assistant\n" + ("" if enable_thinking else "<think>\n\n</think>\n\n")
    tail_len = max(5, len(tokenizer(tail_text, add_special_tokens=False)["input_ids"]))
    special_ids = set(tokenizer.all_special_ids)

    scores = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        texts = [
            tokenizer.apply_chat_template(
                build_messages(q, d, instruction),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            for q, d in chunk
        ]
        raw_ids = tokenizer(texts, padding=False, truncation=False)["input_ids"]
        trunc_ids = [
            _truncate_preserving_tail(ids, max_len, tail_len, special_ids) for ids in raw_ids
        ]
        enc = tokenizer.pad({"input_ids": trunc_ids}, padding=True, return_tensors="pt").to(model.device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        scores.extend((logits[:, yes_id] - logits[:, no_id]).tolist())
    return scores


def main():
    ap = argparse.ArgumentParser(description="Score TREC DL BM25 candidate pools.")
    ap.add_argument("--bm25-run", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--collection", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--limit-queries", type=int, default=None)
    args = ap.parse_args()

    items = load_items_from_bm25(args.bm25_run, args.queries, args.collection, args.limit_queries)
    base_model, adapter_path = resolve_model_paths(args.model, args.base_model)
    model, tokenizer, yes_id, no_id = load_scorer(base_model, adapter_path, args.attn, args.device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    run = {}
    for qid, query, docs in items:
        scores = score_pairs(
            model, tokenizer, yes_id, no_id,
            [(query, text) for _, text in docs],
            args.instruction, args.batch_size, args.max_len, args.enable_thinking,
        )
        run[qid] = {pid: float(s) for (pid, _), s in zip(docs, scores)}

    args.output.write_text(json.dumps(run), encoding="utf-8")
    logger.info("Saved %d queries to %s", len(run), args.output)


if __name__ == "__main__":
    main()
