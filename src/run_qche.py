#!/usr/bin/env python3
"""
run_qche.py
===========
Controlled tuning, ablation, and evaluation runner for QCHE vs. Quam baselines.

Modes:
  --mode tune_dl19   : Fast DL19 hyperparameter sweep (caches deterministic MonoT5
                       scores & dense embeddings in-memory to tune λ, norm, T, c_min/c_max
                       without touching DL20).
  --mode eval        : Uncached end-to-end GPU evaluation of all 6 ablation variants
                       (A–F) + BM25->MonoT5 with exact latency & scored-doc accounting.
                       For DL20, requires --config_json pointing to a frozen DL19 config.
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Dict, List, Tuple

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

from pyterrier_t5 import MonoT5ReRanker
import pyterrier_alpha as pta
from pyterrier.measures import nDCG, R

from qche import (
    QCHE,
    CachedTextLookup,
    FastTextTransformer,
    LexicalBM25Scorer,
    DenseCosineScorer,
)


class CachedMonoT5Scorer(pt.Transformer):
    """Wraps a deterministic MonoT5 scorer with an in-memory (qid, docno) score cache for DL19 tuning."""

    def __init__(self, inner: pt.Transformer):
        self.inner = inner
        self.batch_size = getattr(inner, "batch_size", 16)
        self.cache: Dict[Tuple[str, str], float] = {}

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) == 0:
            return self.inner.transform(df)
        missing_mask = [
            (str(r.qid), str(r.docno)) not in self.cache for r in df.itertuples(index=False)
        ]
        if any(missing_mask):
            sub = df.loc[missing_mask].copy()
            scored = self.inner.transform(sub)
            for r in scored.itertuples(index=False):
                self.cache[(str(r.qid), str(r.docno))] = float(r.score)
        out = df.copy()
        out["score"] = [
            self.cache[(str(r.qid), str(r.docno))] for r in out.itertuples(index=False)
        ]
        return out


class CountingScorer(pt.Transformer):
    """Counts exact reranker calls, documents scored, and scorer GPU time."""

    def __init__(self, inner: pt.Transformer):
        self.inner = inner
        self.batch_size = getattr(inner, "batch_size", 16)
        self.reset()

    def reset(self):
        self.docs_scored = 0
        self.calls = 0
        self.scorer_time_s = 0.0

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        t0 = time.perf_counter()
        out = self.inner.transform(df)
        self.scorer_time_s += time.perf_counter() - t0
        self.docs_scored += len(df)
        self.calls += 1
        return out


def eval_run(run_df: pd.DataFrame, topics: pd.DataFrame, qrels: pd.DataFrame, budget: int):
    """Evaluate a run DataFrame using PyTerrier measures (aggregate + per-query)."""
    measures = [nDCG@10, nDCG@budget, R(rel=2)@budget]
    agg = pt.Evaluate(run_df, qrels, metrics=measures)
    pq = pt.Evaluate(run_df, qrels, metrics=measures, perquery=True)
    return agg, pq


def build_shared_components(batch_size: int, lk: int, dense_model: str, device):
    retriever = pt.terrier.Retriever.from_dataset("msmarco_passage", "terrier_stemmed", wmodel="BM25") % 1000
    corpus_ds = pt.get_dataset("irds:msmarco-passage")
    doc_store = corpus_ds.irds_ref().docs_store()
    text_lookup = CachedTextLookup(doc_store)
    text_tf = FastTextTransformer(text_lookup, field="text")

    monot5 = MonoT5ReRanker(verbose=False, batch_size=batch_size, device=device)
    base_scorer = text_tf >> monot5

    # Extract Terrier index ref for exact corpus IDF in LexicalBM25Scorer
    from jnius import autoclass
    terrier_index = autoclass("org.terrier.structures.IndexFactory").of(retriever.transformer.indexref) \
        if hasattr(retriever, "transformer") else None
    if terrier_index is None:
        # Handle composed pipeline (% 1000 wraps Retriever in RankCutoff)
        inner_ret = getattr(retriever, "left", retriever)
        if hasattr(inner_ret, "index_ref"):
            terrier_index = autoclass("org.terrier.structures.IndexFactory").of(inner_ret.index_ref())
        elif hasattr(inner_ret, "indexref"):
            terrier_index = autoclass("org.terrier.structures.IndexFactory").of(inner_ret.indexref)

    bm25_scorer = LexicalBM25Scorer(text_lookup, terrier_index=terrier_index)
    dense_scorer = DenseCosineScorer(
        text_lookup,
        model_name=dense_model,
        device=str(device),
        batch_size=64,
    )
    laff_graph = pta.Artifact.from_hf("macavaney/msmarco-passage.corpusgraph.bm25.128.laff").to_limit_k(lk)

    return retriever, base_scorer, bm25_scorer, dense_scorer, laff_graph


def run_tune_dl19(args, device):
    print("\n=== MODE: TUNE ON DL19 ONLY ===")
    retriever, base_scorer, bm25_scorer, dense_scorer, laff_graph = build_shared_components(
        args.batch, args.lk, args.dense_model, device
    )
    cached_scorer = CachedMonoT5Scorer(base_scorer)

    dl19 = pt.get_dataset("irds:msmarco-passage/trec-dl-2019/judged")
    topics = dl19.get_topics()
    qrels = dl19.get_qrels()

    print("Running BM25 first-stage retrieval on DL19 (43 queries)...")
    bm25_pool = retriever.transform(topics)

    budget = args.budget
    top_s = args.s
    out_dir = os.path.join(PROJECT_ROOT, "results", "raw_qche", f"tune_dl19_c{budget}")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Reference QuAM_Laff baseline (same fast text lookup)
    ref_qche = QCHE(
        scorer=cached_scorer, corpus_graph=laff_graph,
        num_results=budget, top_k_docs=top_s, batch_size=args.batch,
        hybrid_weights=(1.0, 0.0, 0.0), adaptive_budget=False, verbose=False,
    )
    ref_run = ref_qche.transform(bm25_pool)
    ref_agg, _ = eval_run(ref_run, topics, qrels, budget)
    m_n10, m_nc, m_rc = "nDCG@10", f"nDCG@{budget}", f"R(rel=2)@{budget}"
    print(f"[REF QuAM_Laff c={budget}] nDCG@10={ref_agg[m_n10]:.4f} | {m_nc}={ref_agg[m_nc]:.4f} | {m_rc}={ref_agg[m_rc]:.4f}")

    # 2. Tune Component A weights & normalization (fixed budget)
    weight_grid = [
        (1.0, 0.0, 0.0),
        (0.7, 0.3, 0.0),
        (0.8, 0.2, 0.0),
        (0.7, 0.0, 0.3),
        (0.8, 0.0, 0.2),
        (0.6, 0.2, 0.2),
        (0.5, 0.25, 0.25),
        (0.7, 0.15, 0.15),
        (0.5, 0.15, 0.35),
        (0.4, 0.2, 0.4),
    ]

    tune_rows = []
    for norm in ["min-max", "z-score"]:
        for w in weight_grid:
            if w == (1.0, 0.0, 0.0) and norm == "z-score":
                continue
            q = QCHE(
                scorer=cached_scorer, corpus_graph=laff_graph,
                num_results=budget, top_k_docs=top_s, batch_size=args.batch,
                hybrid_weights=w, bm25_scorer=bm25_scorer, dense_scorer=dense_scorer,
                normalization=norm, adaptive_budget=False, verbose=False,
            )
            run_df = q.transform(bm25_pool)
            agg, _ = eval_run(run_df, topics, qrels, budget)
            row = {
                "stage": "component_A",
                "norm": norm,
                "w_setaff": w[0],
                "w_bm25": w[1],
                "w_dense": w[2],
                "T": np.nan,
                "c_min": budget,
                "c_max": budget,
                "avg_docs_scored": float(np.mean([l["docs_scored"] for l in q.query_logs])),
                "nDCG@10": agg[m_n10],
                m_nc: agg[m_nc],
                m_rc: agg[m_rc],
            }
            tune_rows.append(row)
            print(
                f"  norm={norm:7s} w={w} -> nDCG@10={row['nDCG@10']:.4f} | "
                f"{m_nc}={row[m_nc]:.4f} | R@{budget}={row[m_rc]:.4f}"
            )

    # Select best Component A config (prioritizing R@budget, tie-breaking by nDCG@10)
    comp_a_df = pd.DataFrame(tune_rows)
    best_a = comp_a_df.sort_values([f"R(rel=2)@{budget}", "nDCG@10"], ascending=False).iloc[0]
    best_w = (float(best_a["w_setaff"]), float(best_a["w_bm25"]), float(best_a["w_dense"]))
    best_norm = str(best_a["norm"])
    print(f"\nBest Component A on DL19: norm={best_norm}, weights={best_w}")

    # 3. Calibrate Component B (T, c_min, c_max) so mean docs_scored ≈ budget
    # First inspect warm-up entropy distribution across temperatures
    wu_probe = QCHE(
        scorer=cached_scorer, corpus_graph=laff_graph,
        num_results=budget, top_k_docs=top_s, batch_size=args.batch,
        hybrid_weights=best_w, bm25_scorer=bm25_scorer, dense_scorer=dense_scorer,
        normalization=best_norm, adaptive_budget=True,
        budget_min=budget, budget_max=budget, temperature=1.0, verbose=False,
    )
    wu_probe.transform(bm25_pool)
    # Recompute entropy spread directly from cached warm-up scores
    first_batches = bm25_pool.sort_values(["qid", "score"], ascending=[True, False]).groupby("qid").head(args.batch)
    scored_first = cached_scorer.transform(first_batches)
    wu_scores_by_q = [g["score"].to_numpy() for _, g in scored_first.groupby("qid")]

    print("\nEntropy distribution across temperatures on DL19 warm-up batch (m=16):")
    temp_u_means = {}
    for T in [0.1, 0.25, 0.5, 1.0, 2.0]:
        wu_probe.temperature = T
        us = [wu_probe._compute_entropy(s_arr) for s_arr in wu_scores_by_q]
        temp_u_means[T] = float(np.mean(us))
        print(f"  T={T:4.2f}: min={np.min(us):.3f}, median={np.median(us):.3f}, mean={np.mean(us):.3f}, max={np.max(us):.3f}, std={np.std(us):.3f}")

    # Choose T with good spread (highest std) and set symmetric/calibrated [c_min, c_max]
    # Center budget mapping around mean(u) so mean c(q) ≈ target budget
    budget_candidates = []
    if budget == 100:
        span_opts = [(50, 150), (60, 140), (70, 130)]
    elif budget == 50:
        span_opts = [(25, 75), (30, 70)]
    else:
        span_opts = [(int(0.6 * budget), int(1.4 * budget))]

    best_b_rows = []
    for T in [0.25, 0.5, 1.0]:
        u_mean = temp_u_means[T]
        for half_span in [20, 30, 40, 50]:
            if half_span >= budget - 16:
                continue
            # Solve u_mean * (c_max - c_min) + c_min = budget with c_max - c_min = 2*half_span
            c_min = max(16, int(round(budget - u_mean * (2 * half_span))))
            c_max = c_min + 2 * half_span
            q_b = QCHE(
                scorer=cached_scorer, corpus_graph=laff_graph,
                num_results=budget, top_k_docs=top_s, batch_size=args.batch,
                hybrid_weights=best_w, bm25_scorer=bm25_scorer, dense_scorer=dense_scorer,
                normalization=best_norm, adaptive_budget=True,
                budget_min=c_min, budget_max=c_max, temperature=T, verbose=False,
            )
            run_df = q_b.transform(bm25_pool)
            agg, _ = eval_run(run_df, topics, qrels, budget)
            avg_scored = float(np.mean([l["docs_scored"] for l in q_b.query_logs]))
            row = {
                "stage": "component_B_full",
                "norm": best_norm,
                "w_setaff": best_w[0],
                "w_bm25": best_w[1],
                "w_dense": best_w[2],
                "T": T,
                "c_min": c_min,
                "c_max": c_max,
                "avg_docs_scored": round(avg_scored, 2),
                "nDCG@10": agg[m_n10],
                m_nc: agg[m_nc],
                m_rc: agg[m_rc],
            }
            best_b_rows.append(row)
            tune_rows.append(row)
            print(
                f"  T={T:4.2f} c=[{c_min},{c_max}] avg_scored={avg_scored:5.1f} -> "
                f"nDCG@10={row['nDCG@10']:.4f} | {m_nc}={row[m_nc]:.4f} | R@{budget}={row[m_rc]:.4f}"
            )

    tune_df = pd.DataFrame(tune_rows)
    tune_csv = os.path.join(out_dir, "dl19_tuning_results.csv")
    tune_df.to_csv(tune_csv, index=False)

    # Pick frozen config with matched avg_docs_scored (within +-3 of budget) maximizing R(rel=2)@budget then nDCG@10
    b_df = pd.DataFrame(best_b_rows)
    fair_b = b_df[(b_df["avg_docs_scored"] - budget).abs() <= 3.0]
    if len(fair_b) == 0:
        fair_b = b_df
    best_b = fair_b.sort_values([f"R(rel=2)@{budget}", "nDCG@10"], ascending=False).iloc[0]

    frozen = {
        "tuned_on": "DL19",
        "budget": budget,
        "top_s": top_s,
        "batch_size": args.batch,
        "lk": args.lk,
        "dense_model": args.dense_model,
        "normalization": best_norm,
        "hybrid_weights": list(best_w),
        "temperature": float(best_b["T"]),
        "budget_min": int(best_b["c_min"]),
        "budget_max": int(best_b["c_max"]),
        "dl19_avg_docs_scored": float(best_b["avg_docs_scored"]),
    }
    frozen_path = os.path.join(PROJECT_ROOT, "configs", f"qche_frozen_c{budget}.json")
    with open(frozen_path, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    print(f"\nSaved tuning table -> {tune_csv}")
    print(f"Saved FROZEN config -> {frozen_path}")
    print(json.dumps(frozen, indent=2))


def run_eval(args, device):
    if args.config_json:
        with open(args.config_json, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        if args.dl_type == 20:
            raise ValueError("Refusing to run DL20 without --config_json frozen from DL19 tuning!")
        cfg = {
            "budget": args.budget,
            "top_s": args.s,
            "batch_size": args.batch,
            "lk": args.lk,
            "dense_model": args.dense_model,
            "normalization": "min-max",
            "hybrid_weights": [0.6, 0.2, 0.2],
            "temperature": 0.5,
            "budget_min": max(16, int(0.6 * args.budget)),
            "budget_max": int(1.4 * args.budget),
        }

    budget = int(cfg["budget"])
    top_s = int(cfg["top_s"])
    batch_size = int(cfg["batch_size"])
    lk = int(cfg["lk"])
    w1, w2, w3 = cfg["hybrid_weights"]
    norm = cfg["normalization"]
    T = float(cfg["temperature"])
    c_min = int(cfg["budget_min"])
    c_max = int(cfg["budget_max"])
    dense_model = cfg["dense_model"]

    print(f"\n=== MODE: UNCACHED GPU EVALUATION on DL{args.dl_type} (budget={budget}) ===")
    print("Frozen config:", cfg)

    retriever, base_scorer, bm25_scorer, dense_scorer, laff_graph = build_shared_components(
        batch_size, lk, dense_model, device
    )
    scorer = CountingScorer(base_scorer)

    eval_ds = pt.get_dataset(f"irds:msmarco-passage/trec-dl-20{args.dl_type}/judged")
    topics = eval_ds.get_topics()
    qrels = eval_ds.get_qrels()
    n_queries = len(topics)

    # Pre-run BM25 pool timing cleanly once, and measure full pipeline time per variant
    t_ret0 = time.perf_counter()
    bm25_pool = retriever.transform(topics)
    bm25_time_s = time.perf_counter() - t_ret0
    print(f"BM25 first-stage retrieval completed in {bm25_time_s:.2f}s ({bm25_time_s*1000/n_queries:.2f} ms/q)")

    # Normalize component weights for partial ablations B (SetAff+BM25) and C (SetAff+Dense)
    w_b_sum = w1 + w2
    w_b = (w1 / w_b_sum, w2 / w_b_sum, 0.0) if w_b_sum > 0 else (1.0, 0.0, 0.0)
    w_c_sum = w1 + w3
    w_c = (w1 / w_c_sum, 0.0, w3 / w_c_sum) if w_c_sum > 0 else (1.0, 0.0, 0.0)

    out_dir = os.path.join(PROJECT_ROOT, "results", "raw_qche", f"dl{args.dl_type}_c{budget}")
    os.makedirs(out_dir, exist_ok=True)

    variants = [
        ("BM25_MonoT5", "static", None),
        ("A_QuAM_Laff", "qche", dict(hybrid_weights=(1.0, 0.0, 0.0), adaptive_budget=False)),
        ("B_QuAM_BM25", "qche", dict(hybrid_weights=w_b, adaptive_budget=False)),
        ("C_QuAM_Dense", "qche", dict(hybrid_weights=w_c, adaptive_budget=False)),
        ("D_Hybrid_Fixed", "qche", dict(hybrid_weights=(w1, w2, w3), adaptive_budget=False)),
        ("E_QuAM_AdaptBudget", "qche", dict(hybrid_weights=(1.0, 0.0, 0.0), adaptive_budget=True)),
        ("F_QCHE_Full", "qche", dict(hybrid_weights=(w1, w2, w3), adaptive_budget=True)),
    ]

    summary_rows = []
    perquery_all = []
    all_qlogs = []

    for vname, kind, kw in variants:
        # Clear score caches so latency & GPU work reflect realistic uncached evaluation,
        # while keeping doc_store open and model loaded (fair steady-state inference).
        bm25_scorer._score_cache.clear()
        dense_scorer._score_cache.clear()
        dense_scorer._d_emb.clear()
        dense_scorer._q_emb.clear()
        scorer.reset()

        t0 = time.perf_counter()
        if kind == "static":
            cut_df = bm25_pool[bm25_pool["rank"] < budget].copy()
            run_df = scorer.transform(cut_df)
        else:
            q_mod = QCHE(
                scorer=scorer,
                corpus_graph=laff_graph,
                num_results=budget,
                top_k_docs=top_s,
                batch_size=batch_size,
                normalization=norm,
                bm25_scorer=bm25_scorer,
                dense_scorer=dense_scorer,
                budget_min=c_min,
                budget_max=c_max,
                temperature=T,
                warm_up_m=batch_size,
                verbose=args.verbose,
                **kw,
            )
            run_df = q_mod.transform(bm25_pool)
            for ql in q_mod.query_logs:
                ql["variant"] = vname
                all_qlogs.append(ql)

        elapsed_s = time.perf_counter() - t0 + bm25_time_s
        agg, pq = eval_run(run_df, topics, qrels, budget)
        avg_docs = scorer.docs_scored / n_queries
        lat_ms = (elapsed_s * 1000.0) / n_queries

        m_n10, m_nc, m_rc = "nDCG@10", f"nDCG@{budget}", f"R(rel=2)@{budget}"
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
            "scorer_calls": scorer.calls,
        }
        summary_rows.append(row)
        print(
            f"[{vname:18s}] docs={avg_docs:5.2f} | nDCG@10={row['nDCG@10']:.4f} | "
            f"{m_nc}={row[m_nc]:.4f} | R@{budget}={row[m_rc]:.4f} | "
            f"lat={lat_ms:6.1f} ms/q"
        )

        # Save per-query metrics
        for qid, mdict in pq.items():
            perquery_all.append({
                "dataset": f"DL{args.dl_type}",
                "method": vname,
                "qid": str(qid),
                "nDCG@10": float(mdict[m_n10]),
                m_nc: float(mdict[m_nc]),
                m_rc: float(mdict[m_rc]),
            })

        # Save run file
        pt.io.write_results(run_df, os.path.join(out_dir, f"{vname}.res.gz"))

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(os.path.join(out_dir, "ablation_summary.csv"), index=False)

    pq_df = pd.DataFrame(perquery_all)
    pq_df.to_csv(os.path.join(out_dir, "perquery_ablation.csv"), index=False)

    if all_qlogs:
        pd.DataFrame(all_qlogs).to_csv(os.path.join(out_dir, "qche_query_logs.csv"), index=False)

    # Paired statistical tests vs A_QuAM_Laff
    print(f"\n=== PAIRED SIGNIFICANCE TESTS vs A_QuAM_Laff (DL{args.dl_type}) ===")
    ref_pq = pq_df[pq_df["method"] == "A_QuAM_Laff"].set_index("qid")
    sig_rows = []
    for vname, _, _ in variants:
        if vname in ("BM25_MonoT5", "A_QuAM_Laff"):
            continue
        cur_pq = pq_df[pq_df["method"] == vname].set_index("qid").loc[ref_pq.index]
        for metric_col in ["nDCG@10", f"nDCG@{budget}", f"R(rel=2)@{budget}"]:
            diff = cur_pq[metric_col].values - ref_pq[metric_col].values
            t_stat, t_p = stats.ttest_rel(cur_pq[metric_col].values, ref_pq[metric_col].values)
            try:
                w_stat, w_p = stats.wilcoxon(diff)
            except ValueError:
                w_p = 1.0
            sig_rows.append({
                "dataset": f"DL{args.dl_type}",
                "method": vname,
                "metric": metric_col,
                "mean_delta": round(float(np.mean(diff)), 5),
                "ttest_p": round(float(t_p), 5),
                "wilcoxon_p": round(float(w_p), 5),
            })
            print(f"  {vname:18s} | {metric_col:12s} | delta={np.mean(diff):+.4f} | t-p={t_p:.4f} | wilcoxon-p={w_p:.4f}")

    pd.DataFrame(sig_rows).to_csv(os.path.join(out_dir, "significance_tests.csv"), index=False)
    print(f"\nSaved all evaluation outputs to: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="QCHE Tuning & Evaluation Runner")
    parser.add_argument("--mode", type=str, required=True, choices=["tune_dl19", "eval"])
    parser.add_argument("--dl_type", type=int, default=19, choices=[19, 20])
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--s", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lk", type=int, default=16)
    parser.add_argument("--dense_model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--config_json", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    transformers.logging.set_verbosity_error()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    if args.mode == "tune_dl19":
        run_tune_dl19(args, device)
    else:
        run_eval(args, device)


if __name__ == "__main__":
    main()
