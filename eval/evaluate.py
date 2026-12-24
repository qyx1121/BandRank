#!/usr/bin/env python3
"""
MultiVENT 2.0 within-query ranking evaluation (nDCG@K and Recall@K via pytrec_eval).
"""

import argparse
import glob
import gzip
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

try:
    import pytrec_eval
except ImportError:
    raise SystemExit("pytrec_eval required. Install: pip install pytrec_eval-terrier")


def open_text(path: str):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, "rt", encoding="utf-8")


def load_qrels(path: str, keep_zeros: bool = False) -> dict:
    qrels = defaultdict(dict)
    with open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            qid, docid, rel = parts[0], parts[2], parts[3]
            try:
                rel_i = int(rel)
            except ValueError:
                continue
            if not keep_zeros and rel_i <= 0:
                continue
            qrels[str(qid)][str(docid)] = rel_i
    return dict(qrels)


def load_first_stage(path: str, topk: int = 0) -> dict:
    with open_text(path) as f:
        obj = json.load(f)
    run = {}
    for qid, docmap in obj.items():
        if not isinstance(docmap, dict):
            continue
        items = []
        for docid, score in docmap.items():
            try:
                items.append((str(docid), float(score)))
            except Exception:
                continue
        items.sort(key=lambda x: x[1], reverse=True)
        if topk > 0:
            items = items[:topk]
        run[str(qid)] = dict(items)
    return run


def collect_predictions(pred_dir: str, needed_qids: set, score_field: str = "score", workers: int = 32) -> dict:
    scores = defaultdict(dict)
    n_pairs = 0
    paths = glob.glob(os.path.join(pred_dir, "*.json"))
    fallback_fields = (score_field, "logit_delta", "logit_delta_yes_minus_no", "score", "p_yes")

    def _load(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for obj in tqdm(pool.map(_load, paths), total=len(paths), desc="Loading predictions"):
            if obj is None:
                continue
            for docid, qmap in obj.items():
                if not isinstance(qmap, dict):
                    continue
                for qid, fields in qmap.items():
                    if needed_qids and qid not in needed_qids:
                        continue
                    if isinstance(fields, dict):
                        for field in fallback_fields:
                            if field in fields:
                                try:
                                    scores[qid][docid] = float(fields[field])
                                    n_pairs += 1
                                except (TypeError, ValueError):
                                    pass
                                break
    print(f"[preds] shards={len(paths)} pairs={n_pairs}")
    return scores


def build_reranked_run(model_scores: dict, first_stage: dict, qids, rerank_depth: int, output_depth: int) -> dict:
    run = {}
    for qid in qids:
        stage_scores = first_stage.get(qid, {})
        if not stage_scores:
            continue
        stage_sorted = sorted(stage_scores.items(), key=lambda kv: (-float(kv[1]), str(kv[0])))[:output_depth]
        stage_docs = [str(docid) for docid, _ in stage_sorted]
        stage_score_map = {str(docid): float(s) for docid, s in stage_sorted}

        rerank_docs = stage_docs[: min(rerank_depth, len(stage_docs))]
        q_ms = model_scores.get(qid, {})
        reranked = sorted(
            rerank_docs,
            key=lambda d: (-q_ms.get(d, float("-inf")), -stage_score_map.get(d, -1e9), d),
        )
        used = set(reranked)
        final_docs = (reranked + [d for d in stage_docs if d not in used])[:output_depth]
        total = len(final_docs)
        run[qid] = {docid: float(total - rank) for rank, docid in enumerate(final_docs, start=1)}
    return run


def evaluate(qrels: dict, run: dict, ks=(1, 5, 10, 20, 50, 100)) -> dict:
    metrics = {f"recall_{k}" for k in ks} | {f"ndcg_cut_{k}" for k in ks}
    per_query = pytrec_eval.RelevanceEvaluator(qrels, metrics).evaluate(run)
    if not per_query:
        return {}
    sums = defaultdict(float)
    for mdict in per_query.values():
        for m, v in mdict.items():
            sums[m] += float(v)
    n = len(per_query)
    return {m: sums[m] / n for m in sorted(metrics)}


def print_results(title: str, metrics: dict, ks):
    print("\n" + "=" * 60)
    print(title)
    print("-" * 60)
    for k in ks:
        r = metrics.get(f"recall_{k}", float("nan")) * 100
        n = metrics.get(f"ndcg_cut_{k}", float("nan")) * 100
        print(f"@{k:>3}  nDCG={n:6.2f}  Recall={r:6.2f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="MultiVENT 2.0 nDCG@K / Recall@K evaluation.")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--first-stage", required=True)
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--score-field", default="score",
                        choices=["logit_delta", "logit_delta_yes_minus_no", "score", "p_yes"])
    parser.add_argument("--rerank-depth", type=int, default=100)
    parser.add_argument("--output-depth", type=int, default=100)
    parser.add_argument("--ks", default="1,5,10,20,50,100")
    args = parser.parse_args()

    ks = tuple(int(x.strip()) for x in args.ks.split(",") if x.strip())
    qrels = load_qrels(args.qrels)
    first_stage = load_first_stage(args.first_stage)
    needed_qids = set(qrels.keys()) & set(first_stage.keys())

    model_scores = collect_predictions(args.pred_dir, needed_qids, args.score_field)
    eval_qids = needed_qids & set(model_scores.keys())
    if not eval_qids:
        raise SystemExit("No overlapping queries found.")
    print(f"[eval] queries={len(eval_qids)}")

    qrels_eval = {qid: qrels[qid] for qid in eval_qids}
    baseline_run = {}
    for qid in eval_qids:
        sorted_stage = sorted(first_stage[qid].items(), key=lambda kv: (-float(kv[1]), str(kv[0])))[: args.output_depth]
        total = len(sorted_stage)
        baseline_run[qid] = {str(docid): float(total - rank) for rank, (docid, _) in enumerate(sorted_stage, start=1)}

    print_results("First Stage", evaluate(qrels_eval, baseline_run, ks=ks), ks=ks)
    reranked_run = build_reranked_run(model_scores, first_stage, eval_qids, args.rerank_depth, args.output_depth)
    print_results("Reranked", evaluate(qrels_eval, reranked_run, ks=ks), ks=ks)


if __name__ == "__main__":
    main()
