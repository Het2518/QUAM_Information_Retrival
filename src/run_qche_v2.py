#!/usr/bin/env python3
"""
run_qche_v2.py
==============
QCHE v2 tuning (DL19 only) and uncached GPU evaluation (DL19 + held-out DL20):
  - Reciprocal Rank Fusion (RRF) over SetAff, BM25, and Dense signals
  - Two-stage top-K frontier pre-filtering (prefilter_k) + FP16 dense encoding
  - Rank-Disagreement adaptive budget allocation (Spearman between BM25 & MonoT5)
"""

import argparse
import json
import logging
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
QUAM_REPO = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "quam"))
for p in (SCRIPT_DIR, QUAM_REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

from win_compat import init_windows_compat
init_windows_compat(r"E:\ir_cache")

logging.getLogger("org.terrier.querying.ApplyTermPipeline").setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import torch
import transformers
from scipy import stats
import pyterrier as pt

if not pt.java.started():
    pt.java.init()

from pyterrier.measures import nDCG, R
from run_qche import (
    CachedMonoT5Scorer,
    CountingScorer,
    build_shared_components,
    eval_run,
)
from qche import QCHE


def tune_dl19_v2(args, device):
    print("\n=== MODE: QCHE v2 TUNE ON DL19 ONLY ===")
    retriever, base_scorer, bm25_scorer, dense_scorer, laff_graph = build_shared_components(
        args.batch, args.lk, args.dense_model, device
    )
    cached_scorer = CachedMonoT5Scorer(base_scorer)

    dl19 = pt.get_dataset("irds:msmarco-passage/trec-dl-2019/judged")
    topics = dl19.get_topics()
    qrels = dl19.get_qrels()
    bm25_pool = retriever.transform(topics)

    budget = args.budget
    top_s = args.s
    m_n10, m_nc, m_rc = "nDCG@10", f"nDCG@{budget}", f"R(rel=2)@{budget}"

    out_dir = os.path.join(PROJECT_ROOT, "results", "raw_qche", f"tune_v2_dl19_c{budget}")
    os.makedirs(out_dir, exist_ok=True)

    # Grid over RRF_k, weights, and prefilter_k
    weight_grid = [
        (0.5, 0.2, 0.3),
        (0.5, 0.15, 0.35),
        (0.45, 0.15, 0.4),
        (0.4, 0.2, 0.4),
        (0.35, 0.15, 0.5),
    ]
    rows = []
    for rrf_k in [10, 20, 60]:
        for pf in [48, 64, None]:
            for w in weight_grid:
                q = QCHE(
                    scorer=cached_scorer, corpus_graph=laff_graph,
                    num_results=budget, top_k_docs=top_s, batch_size=args.batch,
                    hybrid_weights=w, bm25_scorer=bm25_scorer, dense_scorer=dense_scorer,
                    normalization="rrf", rrf_k=rrf_k, prefilter_k=pf,
                    adaptive_budget=False, verbose=False,
                )
                run_df = q.transform(bm25_pool)
                agg, _ = eval_run(run_df, topics, qrels, budget)
                joint = 0.4 * agg[m_n10] + 0.6 * agg[m_rc]
                rows.append({
                    "stage": "rrf_grid",
                    "rrf_k": rrf_k,
                    "prefilter_k": pf if pf is not None else -1,
                    "w_setaff": w[0],
                    "w_bm25": w[1],
                    "w_dense": w[2],
                    "c_min": budget,
                    "c_max": budget,
                    "avg_docs_scored": float(np.mean([l["docs_scored"] for l in q.query_logs])),
                    "nDCG@10": agg[m_n10],
                    m_nc: agg[m_nc],
                    m_rc: agg[m_rc],
                    "joint_score": joint,
                })

    grid_df = pd.DataFrame(rows).sort_values("joint_score", ascending=False)
    print("Top 8 RRF + Prefilter configs on DL19 (by 0.4*nDCG@10 + 0.6*R@100):")
    print(grid_df.head(8).to_string(index=False))

    # Pick top prefiltered config (prefilter_k > 0) for fast + high quality
    pf_df = grid_df[grid_df["prefilter_k"] > 0]
    best = pf_df.iloc[0] if len(pf_df) > 0 else grid_df.iloc[0]
    best_w = (float(best["w_setaff"]), float(best["w_bm25"]), float(best["w_dense"]))
    best_rrf_k = int(best["rrf_k"])
    best_pf = int(best["prefilter_k"]) if int(best["prefilter_k"]) > 0 else None

    # Calibrate Rank-Disagreement Budget on DL19 warm-up batch (m=16)
    first_batches = bm25_pool.sort_values(["qid", "score"], ascending=[True, False]).groupby("qid").head(args.batch)
    scored_first = cached_scorer.transform(first_batches)
    probe = QCHE(scorer=cached_scorer, corpus_graph=laff_graph, budget_signal="rank_disagreement", verbose=False)
    us = [probe._compute_rank_disagreement(g["score"].to_numpy()) for _, g in scored_first.groupby("qid")]
    u_mean = float(np.mean(us))
    print(
        f"\nRank-disagreement u(q) on DL19: min={np.min(us):.3f}, median={np.median(us):.3f}, "
        f"mean={u_mean:.3f}, max={np.max(us):.3f}, std={np.std(us):.3f}"
    )

    b_rows = []
    for half_span in [15, 25, 35]:
        c_min = max(16, int(round(budget - u_mean * (2 * half_span))))
        c_max = c_min + 2 * half_span
        q_b = QCHE(
            scorer=cached_scorer, corpus_graph=laff_graph,
            num_results=budget, top_k_docs=top_s, batch_size=args.batch,
            hybrid_weights=best_w, bm25_scorer=bm25_scorer, dense_scorer=dense_scorer,
            normalization="rrf", rrf_k=best_rrf_k, prefilter_k=best_pf,
            adaptive_budget=True, budget_signal="rank_disagreement",
            budget_min=c_min, budget_max=c_max, verbose=False,
        )
        run_df = q_b.transform(bm25_pool)
        agg, _ = eval_run(run_df, topics, qrels, budget)
        avg_scored = float(np.mean([l["docs_scored"] for l in q_b.query_logs]))
        b_rows.append({
            "stage": "disagreement_budget",
            "rrf_k": best_rrf_k,
            "prefilter_k": best_pf if best_pf is not None else -1,
            "w_setaff": best_w[0],
            "w_bm25": best_w[1],
            "w_dense": best_w[2],
            "c_min": c_min,
            "c_max": c_max,
            "avg_docs_scored": round(avg_scored, 2),
            "nDCG@10": agg[m_n10],
            m_nc: agg[m_nc],
            m_rc: agg[m_rc],
            "joint_score": 0.4 * agg[m_n10] + 0.6 * agg[m_rc],
        })
        print(
            f"  rank_disagree c=[{c_min},{c_max}] avg_scored={avg_scored:5.1f} -> "
            f"nDCG@10={agg[m_n10]:.4f} | {m_nc}={agg[m_nc]:.4f} | R@{budget}={agg[m_rc]:.4f}"
        )

    all_df = pd.concat([grid_df, pd.DataFrame(b_rows)], ignore_index=True)
    all_df.to_csv(os.path.join(out_dir, "dl19_v2_tuning.csv"), index=False)

    b_df = pd.DataFrame(b_rows)
    fair_b = b_df[(b_df["avg_docs_scored"] - budget).abs() <= 3.0]
    best_b = (fair_b if len(fair_b) else b_df).sort_values("joint_score", ascending=False).iloc[0]

    frozen = {
        "version": "v2",
        "tuned_on": "DL19",
        "budget": budget,
        "top_s": top_s,
        "batch_size": args.batch,
        "lk": args.lk,
        "dense_model": args.dense_model,
        "normalization": "rrf",
        "rrf_k": best_rrf_k,
        "prefilter_k": best_pf,
        "hybrid_weights": list(best_w),
        "budget_signal": "rank_disagreement",
        "budget_min": int(best_b["c_min"]),
        "budget_max": int(best_b["c_max"]),
        "dl19_avg_docs_scored": float(best_b["avg_docs_scored"]),
    }
    frozen_path = os.path.join(PROJECT_ROOT, "configs", f"qche_v2_frozen_c{budget}.json")
    with open(frozen_path, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    print(f"\nSaved FROZEN v2 config -> {frozen_path}")
    print(json.dumps(frozen, indent=2))


def eval_v2(args, device):
    with open(args.v2_config, "r", encoding="utf-8") as f:
        cfg_v2 = json.load(f)
    with open(args.v1_config, "r", encoding="utf-8") as f:
        cfg_v1 = json.load(f)

    budget = int(cfg_v2["budget"])
    top_s = int(cfg_v2["top_s"])
    batch_size = int(cfg_v2["batch_size"])
    lk = int(cfg_v2["lk"])

    print(f"\n=== UNCACHED GPU EVALUATION v1 vs v2 on DL{args.dl_type} (c={budget}) ===")
    retriever, base_scorer, bm25_scorer, dense_scorer, laff_graph = build_shared_components(
        batch_size, lk, cfg_v2["dense_model"], device
    )
    scorer = CountingScorer(base_scorer)

    eval_ds = pt.get_dataset(f"irds:msmarco-passage/trec-dl-20{args.dl_type}/judged")
    topics = eval_ds.get_topics()
    qrels = eval_ds.get_qrels()
    n_queries = len(topics)

    t_ret0 = time.perf_counter()
    bm25_pool = retriever.transform(topics)
    bm25_time_s = time.perf_counter() - t_ret0

    variants = [
        ("A_QuAM_Laff", dict(hybrid_weights=(1.0, 0.0, 0.0), normalization="min-max", adaptive_budget=False)),
        ("D_Hybrid_v1", dict(hybrid_weights=tuple(cfg_v1["hybrid_weights"]), normalization=cfg_v1["normalization"], adaptive_budget=False)),
        ("G_RRF_Fast64_v2", dict(
            hybrid_weights=tuple(cfg_v2["hybrid_weights"]),
            normalization="rrf",
            rrf_k=cfg_v2["rrf_k"],
            prefilter_k=cfg_v2["prefilter_k"],
            adaptive_budget=False,
        )),
        ("G2_RRF_Full_v2", dict(
            hybrid_weights=(0.35, 0.15, 0.5),
            normalization="rrf",
            rrf_k=10,
            prefilter_k=None,
            adaptive_budget=False,
        )),
        ("H_RRF_Disagree_v2", dict(
            hybrid_weights=tuple(cfg_v2["hybrid_weights"]),
            normalization="rrf",
            rrf_k=cfg_v2["rrf_k"],
            prefilter_k=cfg_v2["prefilter_k"],
            adaptive_budget=True,
            budget_signal="rank_disagreement",
            budget_min=cfg_v2["budget_min"],
            budget_max=cfg_v2["budget_max"],
        )),
    ]

    out_dir = os.path.join(PROJECT_ROOT, "results", "raw_qche", f"v2_dl{args.dl_type}_c{budget}")
    os.makedirs(out_dir, exist_ok=True)
    m_n10, m_nc, m_rc = "nDCG@10", f"nDCG@{budget}", f"R(rel=2)@{budget}"

    summary_rows = []
    pq_rows = []
    qlogs = []

    for vname, kw in variants:
        bm25_scorer._score_cache.clear()
        dense_scorer._score_cache.clear()
        dense_scorer._d_emb.clear()
        dense_scorer._q_emb.clear()
        scorer.reset()

        t0 = time.perf_counter()
        q_mod = QCHE(
            scorer=scorer,
            corpus_graph=laff_graph,
            num_results=budget,
            top_k_docs=top_s,
            batch_size=batch_size,
            bm25_scorer=bm25_scorer,
            dense_scorer=dense_scorer,
            warm_up_m=batch_size,
            verbose=args.verbose,
            **kw,
        )
        run_df = q_mod.transform(bm25_pool)
        elapsed_s = time.perf_counter() - t0 + bm25_time_s
        agg, pq = eval_run(run_df, topics, qrels, budget)
        avg_docs = scorer.docs_scored / n_queries
        lat_ms = (elapsed_s * 1000.0) / n_queries

        row = {
            "dataset": f"DL{args.dl_type}",
            "method": vname,
            "budget_param": budget,
            "avg_docs_scored": round(avg_docs, 2),
            "nDCG@10": round(float(agg[m_n10]), 4),
            m_nc: round(float(agg[m_nc]), 4),
            m_rc: round(float(agg[m_rc]), 4),
            "latency_ms_per_query": round(lat_ms, 2),
            "total_time_s": round(elapsed_s, 2),
        }
        summary_rows.append(row)
        print(
            f"[{vname:18s}] docs={avg_docs:5.2f} | nDCG@10={row['nDCG@10']:.4f} | "
            f"{m_nc}={row[m_nc]:.4f} | R@{budget}={row[m_rc]:.4f} | lat={lat_ms:6.1f} ms/q"
        )
        for qid, mdict in pq.items():
            pq_rows.append({
                "dataset": f"DL{args.dl_type}",
                "method": vname,
                "qid": str(qid),
                m_n10: float(mdict[m_n10]),
                m_nc: float(mdict[m_nc]),
                m_rc: float(mdict[m_rc]),
            })
        for ql in q_mod.query_logs:
            ql["variant"] = vname
            qlogs.append(ql)
        pt.io.write_results(run_df, os.path.join(out_dir, f"{vname}.res.gz"))

    pd.DataFrame(summary_rows).to_csv(os.path.join(out_dir, "v2_summary.csv"), index=False)
    pq_df = pd.DataFrame(pq_rows)
    pq_df.to_csv(os.path.join(out_dir, "v2_perquery.csv"), index=False)
    pd.DataFrame(qlogs).to_csv(os.path.join(out_dir, "v2_query_logs.csv"), index=False)

    print(f"\n=== SIGNIFICANCE vs A_QuAM_Laff (DL{args.dl_type}) ===")
    ref = pq_df[pq_df["method"] == "A_QuAM_Laff"].set_index("qid")
    for vname, _ in variants[1:]:
        cur = pq_df[pq_df["method"] == vname].set_index("qid").loc[ref.index]
        for mc in [m_n10, m_nc, m_rc]:
            diff = cur[mc].values - ref[mc].values
            _, tp = stats.ttest_rel(cur[mc].values, ref[mc].values)
            try:
                _, wp = stats.wilcoxon(diff)
            except ValueError:
                wp = 1.0
            print(f"  {vname:18s} | {mc:12s} | delta={np.mean(diff):+.4f} | t-p={tp:.4f} | wilcoxon-p={wp:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["tune_dl19", "eval"])
    parser.add_argument("--dl_type", type=int, default=19, choices=[19, 20])
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--s", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lk", type=int, default=16)
    parser.add_argument("--dense_model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--v1_config", type=str, default=None)
    parser.add_argument("--v2_config", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    transformers.logging.set_verbosity_error()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "tune_dl19":
        tune_dl19_v2(args, device)
    else:
        eval_v2(args, device)


if __name__ == "__main__":
    main()
