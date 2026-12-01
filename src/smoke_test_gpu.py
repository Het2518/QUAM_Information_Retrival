#!/usr/bin/env python3
"""
smoke_test_gpu.py
=================
1-query end-to-end GPU smoke test for BM25 -> MonoT5 on RTX 3050.
Stores all large caches on E:\ir_cache to preserve C: drive space.
"""

import os
import time

from win_compat import init_windows_compat
init_windows_compat(r"E:\ir_cache")

import torch
import pyterrier as pt

def main():
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        free_mb, total_mb = [x / (1024 ** 2) for x in torch.cuda.mem_get_info(0)]
        print(f"VRAM: {free_mb:.0f} MB free / {total_mb:.0f} MB total")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pt.java.init()
    from pyterrier_t5 import MonoT5ReRanker

    print("\nLoading BM25 Terrier retriever for msmarco_passage...")
    t0 = time.perf_counter()
    retriever = pt.terrier.Retriever.from_dataset("msmarco_passage", "terrier_stemmed", wmodel="BM25")
    print(f"Retriever loaded in {time.perf_counter() - t0:.2f}s")

    print("\nLoading msmarco-passage dataset & DL19 topics...")
    corpus_ds = pt.get_dataset("irds:msmarco-passage")
    dl19 = pt.get_dataset("irds:msmarco-passage/trec-dl-2019/judged")
    topics_1 = dl19.get_topics().iloc[:1].copy()
    print("Test query:", topics_1.to_dict(orient="records")[0])

    print("\nRunning BM25 (top 50)...")
    t1 = time.perf_counter()
    bm25_res = (retriever % 50).transform(topics_1)
    print(f"BM25 returned {len(bm25_res)} docs in {time.perf_counter() - t1:.2f}s")

    print("\nFetching passage text...")
    t2 = time.perf_counter()
    text_pipe = pt.text.get_text(corpus_ds, "text")
    bm25_with_text = text_pipe.transform(bm25_res)
    print(f"Text fetched in {time.perf_counter() - t2:.2f}s")
    print("Sample text:", bm25_with_text["text"].iloc[0][:120], "...")

    print("\nLoading MonoT5ReRanker on", device, "with batch_size=16...")
    t3 = time.perf_counter()
    reranker = MonoT5ReRanker(verbose=True, batch_size=16, device=device)
    print(f"MonoT5 loaded in {time.perf_counter() - t3:.2f}s")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("\nReranking 50 docs for 1 query on GPU...")
    t4 = time.perf_counter()
    reranked = reranker.transform(bm25_with_text)
    dt = time.perf_counter() - t4
    print(f"Reranked {len(reranked)} docs in {dt:.2f}s (est. {dt * 43 / 60:.1f} min for 43 DL19 queries)")
    if torch.cuda.is_available():
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"Peak CUDA VRAM allocated: {peak_mb:.1f} MB")

    print("\nTop 3 reranked results:")
    print(reranked.sort_values("score", ascending=False)[["qid", "docno", "score", "rank"]].head(3))

if __name__ == "__main__":
    main()
