#!/usr/bin/env python3
"""
TREC DL19/DL20 ranking evaluation (nDCG@10 and Recall@10 via pytrec_eval).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pytrec_eval


def load_qrels(path: Path) -> dict:
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                qrels[parts[0]][parts[2]] = int(parts[3])
    return dict(qrels)


def load_run(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {qid: {pid: float(s) for pid, s in docs.items()} for qid, docs in data.items()}


def evaluate(qrels: dict, run: dict, ks=(10,)) -> tuple[dict, int]:
    metrics = {f"ndcg_cut_{k}" for k in ks} | {f"recall_{k}" for k in ks} | {"recip_rank"}
    per_query = pytrec_eval.RelevanceEvaluator(qrels, metrics).evaluate(run)
    qids = [q for q in per_query if q in qrels]
    agg = defaultdict(float)
    for qid in qids:
        for m, v in per_query[qid].items():
            agg[m] += v
    n = max(len(qids), 1)
    return {m: agg[m] / n for m in agg}, len(qids)


def main():
    ap = argparse.ArgumentParser(description="TREC DL nDCG@10 evaluation.")
    ap.add_argument("--qrels", type=Path, nargs="+", required=True)
    ap.add_argument("--bm25-run", type=Path, nargs="*", default=[])
    ap.add_argument("--rerank-run", type=Path, nargs="*", default=[])
    ap.add_argument("--ks", type=int, nargs="+", default=[10])
    args = ap.parse_args()

    if not args.bm25_run and not args.rerank_run:
        ap.error("Provide at least one of --bm25-run or --rerank-run.")
    if args.bm25_run and len(args.bm25_run) != len(args.qrels):
        ap.error("--bm25-run count must match --qrels count.")
    if args.rerank_run and len(args.rerank_run) != len(args.qrels):
        ap.error("--rerank-run count must match --qrels count.")

    macro = defaultdict(lambda: defaultdict(list))
    for idx, qrels_path in enumerate(args.qrels):
        qrels = load_qrels(qrels_path)
        print("\n" + "=" * 60)
        print(f"TREC DL evaluation ({qrels_path.name}, queries={len(qrels)})")
        print("-" * 60)
        header = (
            f"{'Run':<22}"
            + "".join(f"{'nDCG@' + str(k):>10}" for k in args.ks)
            + "".join(f"{'R@' + str(k):>10}" for k in args.ks)
            + f"{'MRR':>8}"
        )
        print(header)
        print("-" * 60)

        pairs = []
        if args.bm25_run:
            pairs.append(("BM25 (first-stage)", args.bm25_run[idx]))
        if args.rerank_run:
            pairs.append(("Reranker", args.rerank_run[idx]))

        for name, run_path in pairs:
            scores, _ = evaluate(qrels, load_run(run_path), tuple(args.ks))
            for m, v in scores.items():
                macro[name][m].append(v)
            row = f"{name:<22}"
            for k in args.ks:
                row += f"{scores.get(f'ndcg_cut_{k}', 0.0) * 100:>10.2f}"
            for k in args.ks:
                row += f"{scores.get(f'recall_{k}', 0.0) * 100:>10.2f}"
            row += f"{scores.get('recip_rank', 0.0) * 100:>8.2f}"
            print(row)
        print("=" * 60)

    if len(args.qrels) > 1:
        print("\nMacro-Average across splits:")
        for name, mdict in macro.items():
            parts = [f"{name:<22}"]
            for k in args.ks:
                vals = mdict[f"ndcg_cut_{k}"]
                parts.append(f"nDCG@{k}={sum(vals) / len(vals) * 100:6.2f}")
            print("  ".join(parts))


if __name__ == "__main__":
    main()
