#!/usr/bin/env python3
"""
Cross-query threshold-transfer evaluation on MMDocIR page-level retrieval.

Reports tr. BA (20 seeded 30/70 query splits), AUC, dev-selected threshold
tau* (in sigmoid space), and untuned BA@0.5.
"""

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np

N_SEEDS = 20
DEV_FRAC = 0.3


def load_first_stage(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def assemble(fs: dict, runs: dict):
    keys, labels, fs_scores = [], [], []
    for qid in sorted(fs.keys()):
        it = fs[qid]
        gt = set(it["page_id"])
        for gi, sc in zip(it["top_k_global_indices"], it["top_k_scores"]):
            local = gi - it["start_idx"]
            keys.append((qid, gi))
            labels.append(1 if local in gt else 0)
            fs_scores.append(float(sc))
    idx = {k: i for i, k in enumerate(keys)}

    scores = {}
    for name, path in runs.items():
        s = np.full(len(keys), np.nan)
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                for gi, sc in zip(d["top_k_global_indices"], d["rerank_scores"]):
                    i = idx.get((d["qid"], gi))
                    if i is not None:
                        s[i] = float(sc)
        scores[name] = s

    qids = np.array([k[0] for k in keys])
    return qids, np.array(labels), scores, np.array(fs_scores)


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
    return float(arr.mean()), float(arr.std()), per_seed, taus


def main():
    ap = argparse.ArgumentParser(description="MMDocIR cross-query calibration (tr. BA + AUC).")
    ap.add_argument("--first-stage", required=True)
    ap.add_argument("--run", action="append", required=True, help="name=results_jsonl; repeatable.")
    ap.add_argument("--baseline", default="first_stage")
    ap.add_argument("--n-dev", type=int, nargs="*", default=[])
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()

    fs = load_first_stage(args.first_stage)
    runs = dict(s.split("=", 1) for s in args.run)
    qids, labels, scores, fs_score = assemble(fs, runs)
    scores["first_stage"] = fs_score

    pos, neg = labels == 1, labels == 0
    print(f"[calib] pairs={len(labels)} queries={len(set(qids))} pos={int(pos.sum())} neg={int(neg.sum())}")
    for name in scores:
        if np.isnan(scores[name]).any():
            scores[name] = np.nan_to_num(scores[name], nan=-1e9)

    order = ["first_stage"] + list(runs.keys())
    base = args.baseline
    results = {}
    for name in order:
        s = scores[name]
        is_reranker = name != "first_stage"
        prob = 1.0 / (1.0 + np.exp(-np.clip(s, -60.0, 60.0))) if is_reranker else s
        m, sd, per_seed, taus = transferred_ba(prob, qids, pos, neg)
        results[name] = {
            "mean": m,
            "std": sd,
            "per_seed": per_seed,
            "auc": auc(prob[pos], prob[neg]),
            "tau_mean": float(np.mean(taus)) if is_reranker else None,
            "ba_05": ba_at_threshold(prob[pos], prob[neg], 0.5) if is_reranker else None,
            "d": cohens_d(prob[pos], prob[neg]),
        }

    print(f"\n{'Run':<14} | {'tr.BA (rel vs irrel)':>20} {'Δ':>10} {'AUC':>6} {'τ*':>7} {'BA@0.5':>7}")
    print("-" * 74)
    for name in order:
        r = results[name]
        if base in results and base != name:
            dm = r["mean"] - results[base]["mean"]
            wins = sum(x > y for x, y in zip(r["per_seed"], results[base]["per_seed"]))
            delta = f"{100 * dm:+5.1f}^{wins}/{N_SEEDS}"
        else:
            delta = ""
        tau_str = f"{r['tau_mean']:7.3f}" if r["tau_mean"] is not None else f"{'--':>7}"
        ba05_str = f"{100 * r['ba_05']:7.1f}" if r["ba_05"] is not None else f"{'--':>7}"
        print(
            f"{name:<14} | {100 * r['mean']:13.2f}±{100 * r['std']:4.2f} "
            f"{delta:>10} {100 * r['auc']:6.1f} {tau_str} {ba05_str}"
        )

    if args.n_dev:
        print("\nLimited-data calibration sweep (tr.BA):")
        print(f"{'Run':<14}" + "".join(f"{'n=' + str(n):>9}" for n in args.n_dev) + f"{'n=30%':>9}")
        for name in order:
            s = scores[name]
            prob = 1.0 / (1.0 + np.exp(-np.clip(s, -60.0, 60.0))) if name != "first_stage" else s
            cells = [f"{100 * transferred_ba(prob, qids, pos, neg, n_dev=n)[0]:9.2f}" for n in args.n_dev]
            cells.append(f"{100 * results[name]['mean']:9.2f}")
            print(f"{name:<14}" + "".join(cells))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        serializable = {k: {kk: vv for kk, vv in v.items() if kk != "per_seed"} for k, v in results.items()}
        args.output_json.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
