#!/usr/bin/env python3
"""
run_baseline.py
===============
Faithful Windows-compatible runner for reproducing the official Quam baselines
using the UNMODIFIED `QUAM` (pyterrier_quam.py) and `GAR` (gar_aff.py) classes.

Differences from upstream quam/run.py (documented in reproduction_notes.md):
1. Calls win_compat.init_windows_compat() so caches reside on E:\\ir_cache and
   ir_datasets works around its Windows NamedTemporaryFile handle bug.
2. Replaces PisaIndex.from_dataset('msmarco_passage').bm25() with PyTerrier's
   Terrier BM25 retriever (pt.terrier.Retriever.from_dataset('msmarco_passage',
   'terrier_stemmed', wmodel='BM25')), because pyterrier_pisa does not ship
   Windows wheels.
3. Wraps the scorer with a non-intrusive call/doc counter + timer so we measure
   exact reranker documents scored and mean latency (ms/query) without altering
   QUAM or GAR behavior.
4. Saves raw outputs strictly inside ir_project/results/raw_baseline/ (separate
   from quam/saved_pyterrier_runs/).
"""

import argparse
import os
import sys
import time
import logging

from win_compat import init_windows_compat
init_windows_compat(r"E:\ir_cache")

# Allow importing unmodified QUAM and GAR from ../quam/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
QUAM_REPO = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "quam"))
if QUAM_REPO not in sys.path:
    sys.path.insert(0, QUAM_REPO)

logging.getLogger("org.terrier.querying.ApplyTermPipeline").setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import torch
import transformers
import pyterrier as pt

pt.java.init()

from pyterrier_t5 import MonoT5ReRanker
from pyterrier_adaptive import CorpusGraph
import pyterrier_alpha as pta
from pyterrier_dr import TasB
from pyterrier.measures import nDCG, R

from gar_aff import GAR
from pyterrier_quam import QUAM


class InstrumentedScorer(pt.Transformer):
    """Non-intrusive wrapper that counts reranker calls/docs and measures time."""

    def __init__(self, inner: pt.Transformer):
        self.inner = inner
        self.batch_size = getattr(inner, "batch_size", 16)
        self.reset_stats()

    def reset_stats(self):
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


class TimedPipeline(pt.Transformer):
    """Records total end-to-end transform time and scorer doc count for a pipeline."""

    def __init__(self, pipe: pt.Transformer, scorer_wrapper: InstrumentedScorer, name: str):
        self.pipe = pipe
        self.scorer_wrapper = scorer_wrapper
        self.name = name
        self.last_stats = {}

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        n_queries = df["qid"].nunique() if "qid" in df.columns else len(df)
        if n_queries == 0:
            return self.pipe.transform(df)
        self.scorer_wrapper.reset_stats()
        t0 = time.perf_counter()
        out = self.pipe.transform(df)
        total_s = time.perf_counter() - t0
        self.last_stats = {
            "method": self.name,
            "num_queries": int(n_queries),
            "total_time_s": round(total_s, 3),
            "latency_ms_per_query": round((total_s * 1000.0) / n_queries, 2),
            "scorer_time_s": round(self.scorer_wrapper.scorer_time_s, 3),
            "docs_scored_total": int(self.scorer_wrapper.docs_scored),
            "avg_docs_scored_per_query": round(self.scorer_wrapper.docs_scored / n_queries, 2),
            "scorer_calls": int(self.scorer_wrapper.calls),
        }
        print(
            f"[STATS] {self.name}: {self.last_stats['latency_ms_per_query']} ms/q | "
            f"avg docs scored: {self.last_stats['avg_docs_scored_per_query']} | "
            f"total: {self.last_stats['total_time_s']}s"
        )
        return out


def main():
    parser = argparse.ArgumentParser(description="Reproduce Quam baselines faithfully.")
    parser.add_argument("--lk", type=int, default=16, help="Graph neighbour limit k")
    parser.add_argument("--dl_type", type=int, default=19, choices=[19, 20], help="TREC DL year (19 or 20)")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed")
    parser.add_argument("--batch", type=int, default=16, help="Batch size b")
    parser.add_argument("--budget", type=int, default=50, help="Reranking budget c")
    parser.add_argument("--s", type=int, default=10, help="Top-s docs for SetAff")
    parser.add_argument("--scorer_mode", type=str, default="cross", choices=["cross", "dual"])
    parser.add_argument("--verbose", action="store_true", help="Show progress bar")
    parser.add_argument("--force_rerun", action="store_true", help="Overwrite saved runs instead of reusing")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    transformers.logging.set_verbosity_error()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Settings: dl=20{args.dl_type} budget={args.budget} s={args.s} batch={args.batch} lk={args.lk} scorer={args.scorer_mode}")

    # First-stage BM25 retriever (Terrier BM25, top 1000)
    retriever = pt.terrier.Retriever.from_dataset("msmarco_passage", "terrier_stemmed", wmodel="BM25") % 1000
    corpus_ds = pt.get_dataset("irds:msmarco-passage")

    if args.scorer_mode == "cross":
        base_scorer = pt.text.get_text(corpus_ds, "text") >> MonoT5ReRanker(
            verbose=False, batch_size=args.batch, device=device
        )
    else:
        base_scorer = pt.text.get_text(corpus_ds, "text") >> TasB.dot(
            batch_size=args.batch, device=device
        )

    scorer = InstrumentedScorer(base_scorer)

    print("Loading corpus_graph and laff_graph from HuggingFace...")
    corpus_graph = CorpusGraph.from_hf("macavaney/msmarco-passage.corpusgraph.bm25.128").to_limit_k(args.lk)
    laff_graph = pta.Artifact.from_hf("macavaney/msmarco-passage.corpusgraph.bm25.128.laff").to_limit_k(args.lk)

    eval_ds = pt.get_dataset(f"irds:msmarco-passage/trec-dl-20{args.dl_type}/judged")
    topics = eval_ds.get_topics()
    qrels = eval_ds.get_qrels()

    names = [
        f"bm25_monot5.c{args.budget}",
        f"GAR.c{args.budget}",
        f"QuAM.c{args.budget}",
        f"GAR_Laff.c{args.budget}",
        f"QuAM_Laff.c{args.budget}",
    ]

    pipelines = [
        TimedPipeline(retriever % args.budget >> scorer, scorer, names[0]),
        TimedPipeline(
            retriever >> GAR(scorer=scorer, corpus_graph=corpus_graph, num_results=args.budget, batch_size=args.batch, verbose=args.verbose),
            scorer,
            names[1],
        ),
        TimedPipeline(
            retriever >> QUAM(scorer=scorer, corpus_graph=corpus_graph, num_results=args.budget, top_k_docs=args.s, batch_size=args.batch, verbose=args.verbose),
            scorer,
            names[2],
        ),
        TimedPipeline(
            retriever >> GAR(scorer=scorer, corpus_graph=laff_graph, num_results=args.budget, batch_size=args.batch, verbose=args.verbose),
            scorer,
            names[3],
        ),
        TimedPipeline(
            retriever >> QUAM(scorer=scorer, corpus_graph=laff_graph, num_results=args.budget, top_k_docs=args.s, batch_size=args.batch, verbose=args.verbose),
            scorer,
            names[4],
        ),
    ]

    save_dir = os.path.join(PROJECT_ROOT, "results", "raw_baseline", f"dl{args.dl_type}_c{args.budget}_s{args.s}")
    os.makedirs(save_dir, exist_ok=True)
    save_mode = "overwrite" if args.force_rerun else "reuse"

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)

    metrics = [nDCG@10, nDCG@args.budget, R(rel=2)@args.budget]

    exp = pt.Experiment(
        pipelines,
        topics,
        qrels,
        metrics,
        names=names,
        save_dir=save_dir,
        save_mode=save_mode,
        perquery=False,
        validate="ignore",
    )

    print("\n=== AGGREGATE RESULTS ===")
    print(exp)

    # Save aggregate metrics CSV
    agg_csv = os.path.join(save_dir, "aggregate_metrics.csv")
    exp.to_csv(agg_csv, index=False)

    # Capture runtime/cost stats immediately before perquery reuse pass
    stats_rows = [p.last_stats for p in pipelines if p.last_stats]
    if stats_rows:
        stats_df = pd.DataFrame(stats_rows)
        stats_csv = os.path.join(save_dir, "runtime_stats.csv")
        stats_df.to_csv(stats_csv, index=False)
        print("\n=== RUNTIME & SCORING COST ===")
        print(stats_df)

    # Also save per-query metrics for failure analysis (T6)
    exp_pq = pt.Experiment(
        pipelines,
        topics,
        qrels,
        metrics,
        names=names,
        save_dir=save_dir,
        save_mode="reuse",
        perquery=True,
        validate="ignore",
    )
    pq_csv = os.path.join(save_dir, "perquery_metrics.csv")
    exp_pq.to_csv(pq_csv, index=False)

    print(f"\nSaved outputs to: {save_dir}")


if __name__ == "__main__":
    main()
