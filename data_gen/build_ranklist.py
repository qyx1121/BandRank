#!/usr/bin/env python3
"""
Assemble BandRank listwise training JSONL from Stage-1 coarse tiers and
Stage-2 multi-permutation rankings via N-run Longest Common Subsequence (LCS).
"""

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List


def extract_run_order(run: dict) -> List[str]:
    label_to_doc = {pair[0]: str(pair[1]) for pair in (run.get("label_order") or []) if len(pair) >= 2}
    ranked = (run.get("parsed") or {}).get("ranked") or []
    out, seen = [], set()
    for item in ranked:
        doc = label_to_doc.get(item.get("label") if isinstance(item, dict) else None)
        if doc is not None and doc not in seen:
            out.append(doc)
            seen.add(doc)
    return out


def lcs_n(seqs: List[List[str]]) -> List[str]:
    """Longest common subsequence across N valid permutation rankings."""
    seqs = [s for s in seqs if s]
    if len(seqs) < 2:
        return list(seqs[0]) if seqs else []
    common = set.intersection(*(set(s) for s in seqs))
    if not common:
        return []
    filtered = tuple(tuple(x for x in s if x in common) for s in seqs)
    n = len(filtered)

    @lru_cache(maxsize=None)
    def dp(idx):
        if any(i == 0 for i in idx):
            return ()
        heads = [filtered[r][idx[r] - 1] for r in range(n)]
        if all(h == heads[0] for h in heads):
            return dp(tuple(i - 1 for i in idx)) + (heads[0],)
        best = ()
        for r in range(n):
            if idx[r] > 0:
                cand = dp(idx[:r] + (idx[r] - 1,) + idx[r + 1 :])
                if len(cand) > len(best):
                    best = cand
        return best

    return list(dp(tuple(len(s) for s in filtered)))


def load_lcs_orders(finegrain_path: Path, min_consistent: int = 2) -> Dict[tuple, List[str]]:
    by_group = defaultdict(list)
    if not finegrain_path or not finegrain_path.exists():
        return {}
    with open(finegrain_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            valid = [r for r in (extract_run_order(er) for er in rec.get("ensemble_runs", [])) if r]
            if len(valid) < 2:
                continue
            consensus = lcs_n(valid)
            if len(consensus) >= min_consistent:
                by_group[(rec["query_id"], int(rec["grade"]))].append((int(rec.get("window", 0)), consensus))
    return {k: [doc for _, docs in sorted(v) for doc in docs] for k, v in by_group.items()}


def main():
    ap = argparse.ArgumentParser(description="Build BandRank rank_list.jsonl via multi-run LCS.")
    ap.add_argument("--candidates", type=Path, required=True, help="Candidate pool JSONL.")
    ap.add_argument("--coarse", type=Path, required=True, help="Stage-1 coarse grading JSONL.")
    ap.add_argument("--finegrain", type=Path, default=None, help="Stage-2 fine-grained ranking JSONL.")
    ap.add_argument("--output", type=Path, required=True, help="Output rank_list JSONL.")
    ap.add_argument("--max-positives", type=int, default=3, help="Max Grade-3 positives per query (0 = unlimited).")
    args = ap.parse_args()

    coarse_grades = {}
    with open(args.coarse, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            g = (r.get("parsed") or {}).get("graded_relevance")
            grade = 0 if g is None else int(g)
            if grade == 3:
                grade = 2
            coarse_grades[(r["query_id"], str(r["doc_id"]))] = grade

    by_query = defaultdict(lambda: {"query": "", "by_grade": defaultdict(list)})
    with open(args.candidates, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            qid, did = c["query_id"], str(c["doc_id"])
            by_query[qid]["query"] = c["query"]
            is_pos = int(c.get("label", 0)) == 1
            grade = 3 if is_pos else coarse_grades.get((qid, did), 0)
            entry = {
                "doc_id": did,
                "grade": grade,
                "label": 1 if is_pos else 0,
                "retrieval_rank": 0 if is_pos else int(c.get("retrieval_rank", 999)),
            }
            for k in ("video_path", "image_path", "passage_text"):
                if k in c:
                    entry[k] = c[k]
            by_query[qid]["by_grade"][grade].append(entry)

    lcs_orders = load_lcs_orders(args.finegrain)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grade_counts = Counter()
    n_queries = 0

    with open(args.output, "w", encoding="utf-8") as fout:
        for qid, info in by_query.items():
            rank_list = []
            for grade in sorted(info["by_grade"].keys(), reverse=True):
                items = info["by_grade"][grade]
                lcs = lcs_orders.get((qid, grade), []) if grade in (1, 2, 3) else []
                by_id = {it["doc_id"]: it for it in items}

                ordered = [by_id[d] for d in lcs if d in by_id]
                placed = {it["doc_id"] for it in ordered}
                for it in sorted(items, key=lambda x: x["retrieval_rank"]):
                    if it["doc_id"] not in placed:
                        ordered.append(it)
                        placed.add(it["doc_id"])

                if grade == 3 and args.max_positives > 0:
                    ordered = ordered[: args.max_positives]

                for fine_rank, it in enumerate(ordered):
                    out_item = {
                        "doc_id": it["doc_id"],
                        "grade": grade,
                        "label": it["label"],
                        "fine_rank": fine_rank,
                    }
                    for k in ("video_path", "image_path", "passage_text"):
                        if k in it:
                            out_item[k] = it[k]
                    rank_list.append(out_item)
                    grade_counts[grade] += 1

            if len(rank_list) < 2:
                continue
            fout.write(json.dumps({"query_id": qid, "query": info["query"], "rank_list": rank_list}, ensure_ascii=False) + "\n")
            n_queries += 1

    print(f"Built {n_queries} rank lists ({sum(grade_counts.values())} pairs) -> {args.output}")
    print(f"Grade distribution: {dict(sorted(grade_counts.items()))}")


if __name__ == "__main__":
    main()
