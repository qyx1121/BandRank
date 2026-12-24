#!/usr/bin/env python3
"""
Cross-query threshold-transfer evaluation on TREC DL19/DL20.

Reports macro-averaged nDCG@10, tr. BA (20 seeded 30/70 query splits on both
judged G0 and G0+unjudged pools), AUC, dev-selected threshold tau*, and BA@0.5.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pytrec_eval

YEARS = ("2019", "2020")
N_SEEDS = 20
DEV_FRAC = 0.3


def load_qrels(paths: dict) -> dict:
    qrels = {}
    for year, p in paths.items():
        table = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                q, _, pid, g = line.split()
                table.setdefault(q, {})[pid] = int(g)
        qrels[year] = table
    return qrels


def load_run(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def assemble(pool_tpl: str, runs: dict, qrels: dict):
    keys, grade_of = [], {}
    for year in YEARS:
        pool = load_run(pool_tpl.format(year=year))
        qtable = qrels[year]
        for qid, docs in pool.items():
            for pid in docs:
                k = (year, qid, pid)
                keys.append(k)
                grade_of[k] = qtable.get(qid, {}).get(pid)
    idx = {k: i for i, k in enumerate(keys)}
    grades = np.array([-1 if grade_of[k] is None else grade_of[k] for k in keys])

    scores = {}
    for name, tpl in runs.items():
        s = np.full(len(keys), np.nan)
        for year in YEARS:
            run = load_run(tpl.format(year=year))
            for qid, docs in run.items():
                for pid, v in docs.items():
                    i = idx.get((year, qid, pid))
                    if i is not None:
                        s[i] = float(v)
        scores[name] = s
    qids = np.array([f"{y}:{q}" for y, q, _ in keys])
    return keys, qids, grades, scores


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


def boundary_masks(grades: np.ndarray, boundary: str, pool: str):
    if boundary == "lower":
        pos = grades == 2
        neg = (grades == 0) if pool == "judged" else ((grades == 0) | (grades == -1))
    elif boundary == "upper":
        pos, neg = grades == 3, grades == 2
    else:
        raise ValueError(boundary)
    return pos, neg


def transferred_ba(scores: np.ndarray, qids: np.ndarray, pos: np.ndarray, neg: np.ndarray, n_dev: int = None):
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
    return float(arr.mean()), float(arr.std()), per_seed, taus


def eval_macro_ndcg10(runs: dict, qrels: dict) -> dict:
    out = {}
    for name, tpl in runs.items():
        yearly = []
        for year in YEARS:
            run = {q: {p: float(v) for p, v in docs.items()} for q, docs in load_run(tpl.format(year=year)).items()}
            per_q = pytrec_eval.RelevanceEvaluator(qrels[year], {"ndcg_cut_10"}).evaluate(run)
            qids = [q for q in per_q if q in qrels[year]]
            yearly.append(100.0 * sum(per_q[q]["ndcg_cut_10"] for q in qids) / max(len(qids), 1))
        out[name] = sum(yearly) / len(yearly)
    return out


def main():
    ap = argparse.ArgumentParser(description="TREC DL19+20 cross-query calibration (tr. BA + AUC).")
    ap.add_argument("--qrels", nargs="+", required=True, help="year=path, e.g. 2019=data/trec/2019qrels-pass.txt")
    ap.add_argument("--pool", required=True, help="Candidate-pool run template with {year}.")
    ap.add_argument("--run", action="append", required=True, help="name=template (with {year}); repeatable.")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--n-dev", type=int, nargs="*", default=[])
    args = ap.parse_args()

    qrels = load_qrels(dict(s.split("=", 1) for s in args.qrels))
    runs = dict(s.split("=", 1) for s in args.run)
    keys, qids, grades, scores = assemble(args.pool, runs, qrels)
    print(f"[calib] pairs={len(keys)} queries={len(set(qids))} unjudged={int((grades == -1).sum())}")

    ndcg = eval_macro_ndcg10(runs, qrels)
    settings = [("lower", "judged"), ("lower", "all"), ("upper", "judged")]
    results = {}

    for name in runs:
        s = np.nan_to_num(scores[name], nan=-1e9)
        is_prob_model = "bm25" not in name.lower()
        prob = 1.0 / (1.0 + np.exp(-np.clip(s, -60.0, 60.0))) if is_prob_model else s
        row = {}
        for boundary, pool in settings:
            pos, neg = boundary_masks(grades, boundary, pool)
            m, sd, per_seed, taus = transferred_ba(prob, qids, pos, neg)
            row[(boundary, pool)] = {
                "mean": m,
                "std": sd,
                "per_seed": per_seed,
                "auc": auc(prob[pos], prob[neg]),
                "tau_mean": float(np.mean(taus)) if is_prob_model else None,
                "ba_05": ba_at_threshold(prob[pos], prob[neg], 0.5) if is_prob_model else None,
            }
        results[name] = row

    base = args.baseline
    print(
        f"\n{'Run':<12} | {'nDCG@10':>7} | "
        f"{'Lower Judged tr.BA':>18} {'Δ':>9} {'AUC':>5} | "
        f"{'Lower All tr.BA':>16} {'Δ':>9} {'AUC':>5} {'τ*':>6} {'BA@0.5':>6} | "
        f"{'Upper G3vG2':>12} {'AUC':>5}"
    )
    print("-" * 138)
    for name in runs:
        row = results[name]

        def fmt(b, p):
            r = row[(b, p)]
            return f"{100 * r['mean']:6.2f}±{100 * r['std']:4.2f}"

        def delta(b, p):
            if not base or base not in results or base == name:
                return ""
            dm = row[(b, p)]["mean"] - results[base][(b, p)]["mean"]
            wins = sum(a > b_ for a, b_ in zip(row[(b, p)]["per_seed"], results[base][(b, p)]["per_seed"]))
            return f"{100 * dm:+5.1f}^{wins}/{N_SEEDS}"

        lj, la, up = row[("lower", "judged")], row[("lower", "all")], row[("upper", "judged")]
        tau_s = f"{la['tau_mean']:6.3f}" if la["tau_mean"] is not None else f"{'--':>6}"
        ba05_s = f"{100 * la['ba_05']:6.1f}" if la["ba_05"] is not None else f"{'--':>6}"
        print(
            f"{name:<12} | {ndcg[name]:7.2f} | "
            f"{fmt('lower', 'judged'):>18} {delta('lower', 'judged'):>9} {100 * lj['auc']:5.1f} | "
            f"{fmt('lower', 'all'):>16} {delta('lower', 'all'):>9} {100 * la['auc']:5.1f} {tau_s} {ba05_s} | "
            f"{fmt('upper', 'judged'):>12} {100 * up['auc']:5.1f}"
        )


if __name__ == "__main__":
    main()
