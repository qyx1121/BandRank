#!/usr/bin/env python3
"""
Cross-query threshold-transfer evaluation on MultiVENT 2.0.

Reports transferred Balanced Accuracy (tr. BA, 20 seeded 30/70 query splits
with dev-frozen threshold tau*), AUC, dev threshold tau*, and untuned BA@0.5.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import collect_predictions, load_first_stage, load_qrels  # noqa: E402

BANDS = {0: (0.0, 0.4), 1: (0.4, 0.6), 2: (0.6, 0.8), 3: (0.8, 1.0)}
N_SEEDS = 20
DEV_FRAC = 0.3


def build_score_map(model_scores: dict, qrels: dict, first_stage: dict, eval_qids, rerank_depth: int, output_depth: int) -> dict:
    """Return {(qid, docid): (grade, score)} over scored candidates in top rerank_depth (-1 = unjudged)."""
    out = {}
    for qid in eval_qids:
        stage_sorted = sorted(first_stage.get(qid, {}).items(), key=lambda kv: (-float(kv[1]), str(kv[0])))[:output_depth]
        rerank_docs = [str(d) for d, _ in stage_sorted[: min(rerank_depth, len(stage_sorted))]]
        qrels_q = qrels.get(qid, {})
        q_ms = model_scores.get(qid, {})
        for docid in rerank_docs:
            if docid not in q_ms:
                continue
            grade = int(qrels_q[docid]) if docid in qrels_q else -1
            out[(qid, docid)] = (grade, float(q_ms[docid]))
    return out


def ba_at_threshold(pos: np.ndarray, neg: np.ndarray, tau: float) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return (float((pos >= tau).mean()) + float((neg < tau).mean())) / 2.0


def best_threshold(pos: np.ndarray, neg: np.ndarray):
    if len(pos) == 0 or len(neg) == 0:
        return None
    sp = np.sort(pos, kind="mergesort")
    sn = np.sort(neg, kind="mergesort")
    cand = np.unique(np.concatenate([sp, sn]))
    taus = np.concatenate([[cand[0] - 1e-9], (cand[:-1] + cand[1:]) / 2.0, [cand[-1]]])
    tpr = 1.0 - np.searchsorted(sp, taus, side="left") / len(sp)
    tnr = np.searchsorted(sn, taus, side="left") / len(sn)
    return float(taus[int(np.argmax((tpr + tnr) / 2.0))])


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    vals = np.concatenate([neg, pos])
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    sv = vals[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = ranks[order[i : j + 1]].mean()
        i = j + 1
    r_pos = ranks[len(neg) :].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def cohens_d(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) < 2 or len(neg) < 2:
        return float("nan")
    n1, n2 = len(pos), len(neg)
    s = math.sqrt(((n1 - 1) * pos.std(ddof=1) ** 2 + (n2 - 1) * neg.std(ddof=1) ** 2) / (n1 + n2 - 2))
    return float((pos.mean() - neg.mean()) / s) if s > 0 else float("nan")


def transferred_ba(scores: np.ndarray, qids: np.ndarray, pos: np.ndarray, neg: np.ndarray, n_dev=None):
    all_q = sorted(set(qids[pos]) | set(qids[neg]))
    per_seed, taus = [], []
    for seed in range(N_SEEDS):
        rng = np.random.RandomState(seed)
        dev_q = set(rng.choice(all_q, size=max(1, int(len(all_q) * DEV_FRAC)), replace=False))
        if n_dev is not None:
            dev_q = set(rng.choice(sorted(dev_q), size=min(n_dev, len(dev_q)), replace=False))
        is_dev = np.isin(qids, sorted(dev_q))
        tau = best_threshold(scores[pos & is_dev], scores[neg & is_dev])
        if tau is None:
            continue
        taus.append(tau)
        per_seed.append(ba_at_threshold(scores[pos & ~is_dev], scores[neg & ~is_dev], tau))
    arr = np.array(per_seed)
    t_arr = np.array(taus)
    return float(arr.mean()), float(arr.std()), per_seed, float(t_arr.mean()), float(t_arr.std())


def boundary_masks(grades: np.ndarray, boundary: str, pool: str):
    if boundary == "lower":
        pos = grades == 2
        neg = (grades == 0) if pool == "judged" else ((grades == 0) | (grades == -1))
    elif boundary == "upper":
        pos, neg = grades == 3, grades == 2
    else:
        raise ValueError(boundary)
    return pos, neg


def main():
    ap = argparse.ArgumentParser(description="MultiVENT 2.0 cross-query threshold-transfer evaluation.")
    ap.add_argument("--run", action="append", required=True, help="name=pred_dir; repeatable.")
    ap.add_argument("--baseline", default=None, help="Run name used as reference for delta / win counts.")
    ap.add_argument("--first-stage", required=True)
    ap.add_argument("--qrels", required=True)
    ap.add_argument("--rerank-depth", type=int, default=100)
    ap.add_argument("--output-depth", type=int, default=100)
    ap.add_argument("--score-field", default="score")
    ap.add_argument("--n-dev", type=int, nargs="*", default=[], help="Optional limited-dev query budgets.")
    ap.add_argument("--output-json", default=None)
    args = ap.parse_args()

    runs = dict(s.split("=", 1) for s in args.run)
    qrels = load_qrels(args.qrels, keep_zeros=True)
    first_stage = load_first_stage(args.first_stage)
    eval_qids = sorted(set(qrels) & set(first_stage))

    score_maps = {}
    for name, pred_dir in runs.items():
        ms = collect_predictions(pred_dir, set(eval_qids), args.score_field)
        score_maps[name] = build_score_map(ms, qrels, first_stage, eval_qids, args.rerank_depth, args.output_depth)

    shared_keys = sorted(set.intersection(*(set(m.keys()) for m in score_maps.values())))
    qids = np.array([k[0] for k in shared_keys])
    first_map = next(iter(score_maps.values()))
    grades = np.array([first_map[k][0] for k in shared_keys])
    print(f"[calib] shared_pairs={len(shared_keys)} queries={len(set(qids))} judged={int((grades >= 0).sum())}")

    settings = [("lower", "judged"), ("lower", "all"), ("upper", "judged")]
    results = {}
    scores_by_run = {}
    for name, smap in score_maps.items():
        s = np.array([smap[k][1] for k in shared_keys], dtype=np.float64)
        scores_by_run[name] = s
        prob = s if args.score_field == "score" else 1.0 / (1.0 + np.exp(-s))
        entry = {}
        for boundary, pool in settings:
            pos, neg = boundary_masks(grades, boundary, pool)
            m, sd, per_seed, tau_m, tau_sd = transferred_ba(prob, qids, pos, neg)
            entry[(boundary, pool)] = {
                "mean": m,
                "std": sd,
                "per_seed": per_seed,
                "auc": auc(prob[pos], prob[neg]),
                "tau_mean": tau_m,
                "tau_std": tau_sd,
                "ba_05": ba_at_threshold(prob[pos], prob[neg], 0.5),
                "n_pos": int(pos.sum()),
                "n_neg": int(neg.sum()),
            }
        entry["d_2v0"] = cohens_d(prob[grades == 2], prob[grades == 0])
        entry["d_3v2"] = cohens_d(prob[grades == 3], prob[grades == 2])
        results[name] = entry

    base = args.baseline
    print(
        f"\n{'Run':<14} | {'Lower Judged tr.BA':>18} {'Δ':>9} {'AUC':>5} {'τ*':>6} | "
        f"{'Lower Unjudg. tr.BA':>19} {'Δ':>9} {'AUC':>5} | "
        f"{'Upper G3vG2 tr.BA':>17} {'AUC':>5} | {'BA@0.5 (J/U)':>12}"
    )
    print("-" * 142)
    for name in runs:
        e = results[name]

        def fmt(b, p):
            r = e[(b, p)]
            return f"{100 * r['mean']:6.2f}±{100 * r['std']:4.2f}"

        def delta(b, p):
            if not base or base not in results or base == name:
                return ""
            dm = e[(b, p)]["mean"] - results[base][(b, p)]["mean"]
            wins = sum(a > b_ for a, b_ in zip(e[(b, p)]["per_seed"], results[base][(b, p)]["per_seed"]))
            return f"{100 * dm:+5.1f}^{wins}/{N_SEEDS}"

        lj, lu, up = e[("lower", "judged")], e[("lower", "all")], e[("upper", "judged")]
        ba05_str = f"{100 * lj['ba_05']:5.1f}/{100 * lu['ba_05']:4.1f}"
        print(
            f"{name:<14} | {fmt('lower', 'judged'):>18} {delta('lower', 'judged'):>9} {100 * lj['auc']:5.1f} {lj['tau_mean']:6.3f} | "
            f"{fmt('lower', 'all'):>19} {delta('lower', 'all'):>9} {100 * lu['auc']:5.1f} | "
            f"{fmt('upper', 'judged'):>17} {100 * up['auc']:5.1f} | {ba05_str:>12}"
        )

    if args.n_dev:
        for pool_label, pool_key in (("judged", "judged"), ("unjudged", "all")):
            print(f"\nLimited-data calibration sweep (lower boundary, {pool_label} negatives, tr.BA):")
            header = f"{'Run':<14}" + "".join(f"{'n=' + str(n):>9}" for n in args.n_dev) + f"{'n=30%':>9}"
            print(header)
            pos, neg = boundary_masks(grades, "lower", pool_key)
            for name in runs:
                s = scores_by_run[name]
                prob = s if args.score_field == "score" else 1.0 / (1.0 + np.exp(-s))
                cells = [f"{100 * transferred_ba(prob, qids, pos, neg, n_dev=n)[0]:9.2f}" for n in args.n_dev]
                cells.append(f"{100 * results[name][('lower', pool_key)]['mean']:9.2f}")
                print(f"{name:<14}" + "".join(cells))

    if args.output_json:
        out = {
            name: {
                f"{b}/{p}": {k: v for k, v in e[(b, p)].items() if k != "per_seed"}
                for b, p in settings
            } | {"d_2v0": e["d_2v0"], "d_3v2": e["d_3v2"]}
            for name, e in results.items()
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved metrics to: {args.output_json}")


if __name__ == "__main__":
    main()
