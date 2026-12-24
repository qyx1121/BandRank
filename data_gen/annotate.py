#!/usr/bin/env python3
"""
Two-stage VLM training-data annotation for BandRank (Sec. 3.1 & Appendix B).

  Stage 1 (coarse):    pointwise grading of negative candidates into Grades 0-3.
  Stage 2 (finegrain): listwise tie-breaking within Grades 1-3 across 5 input
                       permutations (identity, reversal, and 3 seeded shuffles)
                       over windows of at most 5 candidates (A-E).

Requires an OpenAI-compatible vLLM server hosting Qwen/Qwen3.6-27B.
"""

import argparse
import json
import logging
import random
import string
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from openai import OpenAI

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "prompts"
BENCHMARK_MODALITY = {"multivent": "video", "mmdocir": "image", "trec": "text"}
GRADES_TO_RANK = (1, 2, 3)


class EndpointPool:
    def __init__(self, endpoints: List[str], timeout: float = 300.0):
        self.clients = [
            OpenAI(base_url=f"{e.rstrip('/')}/v1", api_key="EMPTY", timeout=timeout, max_retries=0)
            for e in endpoints
        ]
        self._idx = 0
        self._lock = threading.Lock()

    def next(self) -> OpenAI:
        with self._lock:
            client = self.clients[self._idx % len(self.clients)]
            self._idx += 1
            return client


def parse_json_response(raw: str):
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        end = -1 if (lines and lines[-1].strip() == "```") else len(lines)
        text = "\n".join(lines[1:end]).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _file_url(path: str) -> str:
    if path.startswith(("http://", "https://", "file://")):
        return path
    return f"file://{Path(path).resolve()}"


def call_vlm(
    pool: EndpointPool,
    model: str,
    system_prompt: str,
    user_content,
    max_tokens: int = 2048,
    max_retries: int = 3,
) -> dict:
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = pool.next().chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=max_tokens,
                temperature=0.7,
                top_p=0.8,
                presence_penalty=1.5,
                extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}},
            )
            raw = resp.choices[0].message.content or ""
            return {"raw": raw, "parsed": parse_json_response(raw), "error": None}
        except Exception as e:
            last_err = str(e)
            if attempt < max_retries:
                time.sleep(3.0 * attempt)
    return {"raw": "", "parsed": None, "error": last_err}


def build_coarse_user_content(modality: str, query: str, item: dict):
    if modality == "video":
        return [
            {"type": "text", "text": f"original_query: {query}"},
            {"type": "text", "text": "video: <video>"},
            {"type": "video_url", "video_url": {"url": _file_url(item["video_path"])}},
            {"type": "text", "text": "Grade the video strictly on its actual visual content, in the JSON format specified above."},
        ]
    if modality == "image":
        return [
            {"type": "text", "text": f"query: {query}"},
            {"type": "text", "text": "page_image: <image>"},
            {"type": "image_url", "image_url": {"url": _file_url(item["image_path"])}},
            {"type": "text", "text": "Grade the page strictly on its visual and textual content, in the JSON format specified above."},
        ]
    passage = item.get("passage_text") or item.get("doc_text") or item.get("text", "")
    return (
        f"query: {query}\n"
        f"passage: {passage}\n\n"
        "Grade the passage strictly on its textual content, in the JSON format specified above."
    )


def build_finegrain_user_content(modality: str, query: str, labeled_items: List[tuple]):
    if modality == "video":
        content = [{"type": "text", "text": f"original_query: {query}\n"}]
        for label, it in labeled_items:
            content.append({"type": "text", "text": f"Video {label}: <video>"})
            content.append({"type": "video_url", "video_url": {"url": _file_url(it["video_path"])}})
        content.append({
            "type": "text",
            "text": "\nRank the videos on their actual visual content, in the JSON format specified above.",
        })
        return content

    if modality == "image":
        content = [{"type": "text", "text": f"query: {query}\n"}]
        for label, it in labeled_items:
            content.append({"type": "text", "text": f"Page {label}: <image>"})
            content.append({"type": "image_url", "image_url": {"url": _file_url(it["image_path"])}})
        content.append({
            "type": "text",
            "text": "\nRank the pages on their visual and textual content, in the JSON format specified above.",
        })
        return content

    lines = [f"query: {query}"]
    for label, it in labeled_items:
        passage = it.get("passage_text") or it.get("doc_text") or it.get("text", "")
        lines.append(f"Passage {label}: {passage}")
    lines.append("\nRank the passages on their textual content, in the JSON format specified above.")
    return "\n".join(lines)


def gen_permutations(n: int, n_runs: int = 5, seed: int = 42) -> List[List[int]]:
    """Identity order, its reversal, and (n_runs - 2) seeded random shuffles."""
    if n_runs <= 1:
        return [list(range(n))]
    perms = [list(range(n)), list(range(n - 1, -1, -1))]
    rng = random.Random(seed)
    for _ in range(n_runs - 2):
        p = list(range(n))
        rng.shuffle(p)
        perms.append(p)
    return perms


def load_candidates(path: Path) -> List[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def run_coarse(args):
    modality = BENCHMARK_MODALITY[args.benchmark]
    prompt_path = args.prompt or (PROMPTS_DIR / f"{args.benchmark}_coarse.txt")
    system_prompt = prompt_path.read_text(encoding="utf-8").strip()

    candidates = load_candidates(args.candidates)
    negatives = [c for c in candidates if int(c.get("label", 0)) == 0]

    done = set()
    if args.output.exists():
        with open(args.output, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if not r.get("error"):
                        done.add((r["query_id"], str(r["doc_id"])))

    todo = [c for c in negatives if (c["query_id"], str(c["doc_id"])) not in done]
    logger.info("Stage 1 coarse tiering: %d pending (%d already done, positives skipped)", len(todo), len(done))
    if not todo:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pool = EndpointPool(args.endpoints, timeout=args.timeout)
    workers = args.workers or (len(args.endpoints) * 8)
    wlock = threading.Lock()
    pbar = tqdm(total=len(todo), desc="Stage 1 (coarse)") if tqdm else None

    def _score_one(item):
        user_content = build_coarse_user_content(modality, item["query"], item)
        res = call_vlm(pool, args.model, system_prompt, user_content, max_tokens=args.max_tokens)
        out = {
            "query_id": item["query_id"],
            "query": item["query"],
            "doc_id": str(item["doc_id"]),
            "retrieval_rank": int(item.get("retrieval_rank", 999)),
            "parsed": res["parsed"],
            "raw": res["raw"],
            "error": res["error"],
        }
        for k in ("video_path", "image_path", "passage_text"):
            if k in item:
                out[k] = item[k]
        return out

    with open(args.output, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_score_one, it) for it in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            with wlock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            if pbar:
                pbar.update(1)
    if pbar:
        pbar.close()


def _assemble_coarse_groups(candidates: List[dict], coarse_path: Path) -> Dict[str, dict]:
    coarse_grades = {}
    with open(coarse_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            parsed = r.get("parsed") or {}
            g = parsed.get("graded_relevance")
            grade = 0 if g is None else int(g)
            if grade == 3:
                grade = 2
            coarse_grades[(r["query_id"], str(r["doc_id"]))] = grade

    by_query = defaultdict(lambda: {"query": "", "by_grade": defaultdict(list)})
    for c in candidates:
        qid, did = c["query_id"], str(c["doc_id"])
        by_query[qid]["query"] = c["query"]
        is_pos = int(c.get("label", 0)) == 1
        grade = 3 if is_pos else coarse_grades.get((qid, did), 0)
        entry = {
            "doc_id": did,
            "label": 1 if is_pos else 0,
            "retrieval_rank": 0 if is_pos else int(c.get("retrieval_rank", 999)),
        }
        for k in ("video_path", "image_path", "passage_text"):
            if k in c:
                entry[k] = c[k]
        by_query[qid]["by_grade"][grade].append(entry)
    return by_query


def run_finegrain(args):
    modality = BENCHMARK_MODALITY[args.benchmark]
    prompt_path = args.prompt or (PROMPTS_DIR / f"{args.benchmark}_finegrain.txt")
    system_prompt = prompt_path.read_text(encoding="utf-8").strip()

    candidates = load_candidates(args.candidates)
    by_query = _assemble_coarse_groups(candidates, args.coarse)

    windows = []
    for qid, info in by_query.items():
        for grade in GRADES_TO_RANK:
            items = sorted(info["by_grade"].get(grade, []), key=lambda x: x["retrieval_rank"])
            if len(items) < 2:
                continue
            items = items[: args.max_per_grade]
            for w_idx in range(0, len(items), args.window_size):
                chunk = items[w_idx : w_idx + args.window_size]
                if len(chunk) >= 2:
                    windows.append({
                        "query_id": qid,
                        "query": info["query"],
                        "grade": grade,
                        "window": w_idx // args.window_size,
                        "items": chunk,
                    })

    done = set()
    if args.output.exists():
        with open(args.output, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["query_id"], int(r["grade"]), int(r["window"])))

    todo = [w for w in windows if (w["query_id"], w["grade"], w["window"]) not in done]
    logger.info("Stage 2 fine-grained ranking: %d pending windows (%d done)", len(todo), len(done))
    if not todo:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pool = EndpointPool(args.endpoints, timeout=args.timeout)
    workers = args.workers or (len(args.endpoints) * 4)
    wlock = threading.Lock()
    pbar = tqdm(total=len(todo), desc="Stage 2 (finegrain)") if tqdm else None

    def _rank_window(win):
        items = win["items"]
        letters = list(string.ascii_uppercase[: len(items)])
        perms = gen_permutations(len(items), n_runs=args.n_permutations, seed=args.seed)
        runs = []
        for perm in perms:
            permuted = [items[i] for i in perm]
            labeled = list(zip(letters, permuted))
            user_content = build_finegrain_user_content(modality, win["query"], labeled)
            res = call_vlm(pool, args.model, system_prompt, user_content, max_tokens=args.max_tokens)
            runs.append({
                "label_order": [[lab, it["doc_id"]] for lab, it in labeled],
                "parsed": res["parsed"],
                "error": res["error"],
            })
        return {
            "query_id": win["query_id"],
            "query": win["query"],
            "grade": win["grade"],
            "window": win["window"],
            "n_permutations": args.n_permutations,
            "candidates": [{"doc_id": it["doc_id"], "retrieval_rank": it["retrieval_rank"]} for it in items],
            "ensemble_runs": runs,
        }

    with open(args.output, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_rank_window, w) for w in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            with wlock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            if pbar:
                pbar.update(1)
    if pbar:
        pbar.close()


def main():
    ap = argparse.ArgumentParser(description="BandRank two-stage VLM annotation pipeline.")
    sub = ap.add_subparsers(dest="stage", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--benchmark", choices=["multivent", "mmdocir", "trec"], required=True)
    common.add_argument("--candidates", type=Path, required=True, help="Input candidate pool JSONL.")
    common.add_argument("--output", type=Path, required=True, help="Output JSONL.")
    common.add_argument("--prompt", type=Path, default=None, help="Optional custom system prompt file.")
    common.add_argument("--model", default="Qwen/Qwen3.6-27B")
    common.add_argument("--endpoints", nargs="+", default=["http://127.0.0.1:8000"])
    common.add_argument("--workers", type=int, default=None)
    common.add_argument("--max-tokens", type=int, default=2048)
    common.add_argument("--timeout", type=float, default=300.0)

    sub.add_parser("coarse", parents=[common], help="Stage 1: coarse-grained tiering.")

    fg = sub.add_parser("finegrain", parents=[common], help="Stage 2: fine-grained intra-tier ranking.")
    fg.add_argument("--coarse", type=Path, required=True, help="Stage-1 coarse output JSONL.")
    fg.add_argument("--window-size", type=int, default=5)
    fg.add_argument("--max-per-grade", type=int, default=5)
    fg.add_argument("--n-permutations", type=int, default=5)
    fg.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.stage == "coarse":
        run_coarse(args)
    else:
        run_finegrain(args)


if __name__ == "__main__":
    main()
