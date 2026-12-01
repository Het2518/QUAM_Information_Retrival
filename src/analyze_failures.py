#!/usr/bin/env python3
"""
analyze_failures.py
===================
Query-level failure analysis on TREC DL19 (validation set ONLY — no DL20 tuning).
Produces:
  - analysis/query_analysis.csv (full per-query metrics, deltas, and initial-batch stats)
  - Detailed console report of top gainers, top losers, zero-recall queries, and
    initial-batch score entropy correlations to motivate QCHE.
"""

import gzip
import os
import sys
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, SCRIPT_DIR)

from win_compat import init_windows_compat
init_windows_compat(r"E:\ir_cache")

import ir_datasets
import ir_measures


def read_run_df(path: str) -> pd.DataFrame:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                rows.append({
                    "qid": parts[0],
                    "docno": parts[2],
                    "rank": int(parts[3]),
                    "score": float(parts[4]),
                })
    return pd.DataFrame(rows)


def compute_entropy(scores: np.ndarray, T: float = 1.0) -> float:
    if len(scores) <= 1:
        return 1.0
    s = (scores / T) - np.max(scores / T)
    p = np.exp(s)
    p = p / np.sum(p)
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)) / np.log(len(scores)))


def main():
    ds = ir_datasets.load("msmarco-passage/trec-dl-2019/judged")
    doc_store = ds.docs_store()
    topics = {q.query_id: q.text for q in ds.queries_iter()}
    qrels_df = pd.DataFrame(
        [{"qid": q.query_id, "docno": q.doc_id, "rel": q.relevance} for q in ds.qrels_iter()]
    )
    rel2_counts = qrels_df[qrels_df["rel"] >= 2].groupby("qid")["docno"].count().to_dict()
    rel_map = {
        (row.qid, row.docno): row.rel for row in qrels_df.itertuples(index=False)
    }

    rows = []
    for c, s in [(50, 10), (100, 30), (1000, 300)]:
        base_dir = os.path.join(PROJECT_ROOT, "results", "raw_baseline", f"dl19_c{c}_s{s}")
        pq = pd.read_csv(os.path.join(base_dir, "perquery_metrics.csv"))
        pq["qid"] = pq["qid"].astype(str)

        run_base = read_run_df(os.path.join(base_dir, f"bm25_monot5.c{c}.res.gz"))
        run_quam = read_run_df(os.path.join(base_dir, f"QuAM_Laff.c{c}.res.gz"))
        run_gar = read_run_df(os.path.join(base_dir, f"GAR_Laff.c{c}.res.gz"))

        # Group runs by qid
        base_by_q = {q: g for q, g in run_base.groupby("qid")}
        quam_by_q = {q: g for q, g in run_quam.groupby("qid")}

        piv_rec = pq[pq["measure"] == f"R(rel=2)@{c}"].pivot(index="qid", columns="name", values="value")
        piv_n10 = pq[pq["measure"] == "nDCG@10"].pivot(index="qid", columns="name", values="value")
        piv_nc = pq[pq["measure"] == f"nDCG@{c}"].pivot(index="qid", columns="name", values="value")

        for qid in sorted(topics.keys()):
            b_docs = set(base_by_q[qid].sort_values("rank").head(c)["docno"]) if qid in base_by_q else set()
            q_docs = set(quam_by_q[qid].sort_values("rank").head(c)["docno"]) if qid in quam_by_q else set()

            b_rel2 = sum(1 for d in b_docs if rel_map.get((qid, d), 0) >= 2)
            q_rel2 = sum(1 for d in q_docs if rel_map.get((qid, d), 0) >= 2)
            rescued_rel2 = sum(1 for d in (q_docs - b_docs) if rel_map.get((qid, d), 0) >= 2)
            dropped_rel2 = sum(1 for d in (b_docs - q_docs) if rel_map.get((qid, d), 0) >= 2)
            new_candidates = len(q_docs - b_docs)

            # Initial batch entropy proxy (top-16 from static BM25->MonoT5)
            init_scores = base_by_q[qid].sort_values("score", ascending=False)["score"].values[:16] if qid in base_by_q else np.array([])
            u_t1 = compute_entropy(init_scores, T=1.0)
            u_t2 = compute_entropy(init_scores, T=2.0)

            r_base = float(piv_rec.loc[qid, f"bm25_monot5.c{c}"])
            r_quam = float(piv_rec.loc[qid, f"QuAM_Laff.c{c}"])
            n10_base = float(piv_n10.loc[qid, f"bm25_monot5.c{c}"])
            n10_quam = float(piv_n10.loc[qid, f"QuAM_Laff.c{c}"])

            rows.append({
                "budget": c,
                "qid": qid,
                "query": topics[qid],
                "query_words": len(topics[qid].split()),
                "num_rel2_total": int(rel2_counts.get(qid, 0)),
                "bm25_pool_size": len(b_docs),
                "new_graph_candidates": new_candidates,
                "bm25_rel2_found": b_rel2,
                "quam_laff_rel2_found": q_rel2,
                "rescued_rel2": rescued_rel2,
                "dropped_rel2": dropped_rel2,
                "bm25_recall": r_base,
                "gar_recall": float(piv_rec.loc[qid, f"GAR.c{c}"]),
                "quam_gc_recall": float(piv_rec.loc[qid, f"QuAM.c{c}"]),
                "gar_laff_recall": float(piv_rec.loc[qid, f"GAR_Laff.c{c}"]),
                "quam_laff_recall": r_quam,
                "recall_delta": r_quam - r_base,
                "bm25_ndcg10": n10_base,
                "quam_laff_ndcg10": n10_quam,
                "ndcg10_delta": n10_quam - n10_base,
                "bm25_ndcg_c": float(piv_nc.loc[qid, f"bm25_monot5.c{c}"]),
                "quam_laff_ndcg_c": float(piv_nc.loc[qid, f"QuAM_Laff.c{c}"]),
                "entropy_T1": round(u_t1, 4),
                "entropy_T2": round(u_t2, 4),
            })

    out_df = pd.DataFrame(rows)
    out_csv = os.path.join(PROJECT_ROOT, "analysis", "query_analysis.csv")
    out_df.to_csv(out_csv, index=False)
    print(f"Saved {len(out_df)} rows to {out_csv}\n")

    for c in [50, 100, 1000]:
        sub = out_df[out_df["budget"] == c]
        print(f"=== DL19 Budget c={c} ===")
        print(f"  Mean recall delta: {sub['recall_delta'].mean():+.4f} | Rescued rel2: {sub['rescued_rel2'].sum()} | Dropped rel2: {sub['dropped_rel2'].sum()}")
        print(f"  Improved: {(sub['recall_delta'] > 0).sum()} | Hurt: {(sub['recall_delta'] < 0).sum()} | Tie: {(sub['recall_delta'] == 0).sum()}")
        print(f"  Corr(entropy_T1, recall_delta): {sub['entropy_T1'].corr(sub['recall_delta']):+.4f}")
        print(f"  Corr(entropy_T1, quam_laff_recall): {sub['entropy_T1'].corr(sub['quam_laff_recall']):+.4f}")

        print("  Top 3 Gains:")
        for _, r in sub.sort_values("recall_delta", ascending=False).head(3).iterrows():
            print(f"    qid={r['qid']} ('{r['query']}'): {r['bm25_recall']:.3f} -> {r['quam_laff_recall']:.3f} (rescued={r['rescued_rel2']}, dropped={r['dropped_rel2']}, u={r['entropy_T1']:.3f})")
        print("  Top 3 Losses:")
        for _, r in sub.sort_values("recall_delta", ascending=True).head(3).iterrows():
            print(f"    qid={r['qid']} ('{r['query']}'): {r['bm25_recall']:.3f} -> {r['quam_laff_recall']:.3f} (rescued={r['rescued_rel2']}, dropped={r['dropped_rel2']}, u={r['entropy_T1']:.3f})")

    # Inspect specific interesting failure cases (c=100)
    sub100 = out_df[out_df["budget"] == 100]
    print("\n=== Representative Case Inspection (c=100) ===")
    cases = list(sub100.sort_values("recall_delta", ascending=False).head(3)["qid"]) + \
            list(sub100.sort_values("recall_delta", ascending=True).head(3)["qid"]) + \
            list(sub100[sub100["quam_laff_recall"] == 0]["qid"]) + \
            list(sub100[sub100["bm25_pool_size"] < 100]["qid"])
    seen = set()
    for qid in cases:
        if qid in seen:
            continue
        seen.add(qid)
        r = sub100[sub100["qid"] == qid].iloc[0]
        print(f"\n[qid={qid}] \"{r['query']}\" (rel>=2 total={r['num_rel2_total']}, bm25_pool={r['bm25_pool_size']})")
        print(f"  c=100: BM25 R@100={r['bm25_recall']:.3f} nDCG@10={r['bm25_ndcg10']:.3f} | QuAM_Laff R@100={r['quam_laff_recall']:.3f} nDCG@10={r['quam_laff_ndcg10']:.3f}")
        print(f"  new_graph_candidates={r['new_graph_candidates']}, rescued_rel2={r['rescued_rel2']}, dropped_rel2={r['dropped_rel2']}, entropy_T1={r['entropy_T1']}")
        # Show top 2 retrieved texts and 1 missed relevant text
        base_run = read_run_df(os.path.join(PROJECT_ROOT, "results", "raw_baseline", "dl19_c100_s30", "bm25_monot5.c100.res.gz"))
        quam_run = read_run_df(os.path.join(PROJECT_ROOT, "results", "raw_baseline", "dl19_c100_s30", "QuAM_Laff.c100.res.gz"))
        q_base = base_run[base_run["qid"] == qid].sort_values("rank")
        q_quam = quam_run[quam_run["qid"] == qid].sort_values("rank")
        if len(q_quam) > 0:
            top_d = q_quam.iloc[0]["docno"]
            print(f"  Top-1 QuAM_Laff doc ({top_d}, rel={rel_map.get((qid, top_d), 0)}): {doc_store.get(top_d).text[:140]}...")
        missed_rel = [d for d in qrels_df[(qrels_df["qid"] == qid) & (qrels_df["rel"] >= 2)]["docno"] if d not in set(q_quam["docno"])]
        if missed_rel:
            md = missed_rel[0]
            print(f"  Sample missed rel>=2 doc ({md}): {doc_store.get(md).text[:140]}...")


if __name__ == "__main__":
    main()
