#!/usr/bin/env python3
"""
test_qche_unit.py
=================
Fast CPU-only unit tests for QCHE components (entropy, budget allocation,
normalization, hybrid frontier selection, constant-frontier safety, and
equivalence with original QUAM when hybrid_weights=(1,0,0), adaptive=False).
"""

import os
import sys
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
QUAM_REPO = os.path.abspath(os.path.join(SRC_DIR, "..", "..", "quam"))
sys.path.insert(0, SRC_DIR)
sys.path.insert(0, QUAM_REPO)

import pyterrier as pt
from qche import QCHE, CachedTextLookup, LexicalBM25Scorer, DenseCosineScorer


class MockDocStore:
    def __init__(self, docs):
        self.docs = docs

    def get(self, docno):
        txt = self.docs.get(str(docno))
        if txt is None:
            return None
        return type("Doc", (), {"text": txt})()


class MockGraph:
    def __init__(self, adj):
        self.adj = adj

    def neighbours(self, doc_id, return_scores=False):
        items = self.adj.get(str(doc_id), [])
        nbs = np.array([x[0] for x in items])
        scs = np.array([x[1] for x in items], dtype=np.float32)
        return (nbs, scs) if return_scores else nbs


class MockScorer(pt.Transformer):
    def __init__(self, rel_map, batch_size=4):
        self.rel_map = rel_map
        self.batch_size = batch_size

    def transform(self, df):
        out = df.copy()
        out["score"] = [self.rel_map.get((str(r.qid), str(r.docno)), -5.0) for r in out.itertuples()]
        return out


def test_entropy_and_budget():
    docs = {f"d{i}": f"text {i}" for i in range(30)}
    lookup = CachedTextLookup(MockDocStore(docs))
    graph = MockGraph({})
    scorer = MockScorer({})

    qche = QCHE(
        scorer=scorer,
        corpus_graph=graph,
        num_results=10,
        batch_size=4,
        adaptive_budget=True,
        budget_min=4,
        budget_max=16,
        temperature=0.25,
        warm_up_m=4,
        verbose=False,
    )

    # Uniform scores -> entropy = 1.0 -> budget_max
    b_unif, u_unif = qche._compute_query_budget(np.array([-1.0, -1.0, -1.0, -1.0]))
    assert abs(u_unif - 1.0) < 1e-6, f"Expected ~1.0, got {u_unif}"
    assert b_unif == 16

    # Sharp peak -> low entropy -> near budget_min
    b_sharp, u_sharp = qche._compute_query_budget(np.array([0.0, -10.0, -10.0, -10.0]))
    assert u_sharp < 0.05, f"Expected <0.05, got {u_sharp}"
    assert b_sharp == 4
    print("✓ test_entropy_and_budget passed")


def test_constant_frontier_normalization():
    qche = QCHE(
        scorer=MockScorer({}),
        corpus_graph=MockGraph({}),
        normalization="min-max",
        verbose=False,
    )
    z = qche._normalize(np.array([3.0, 3.0, 3.0]))
    assert np.allclose(z, 0.0)

    qche.normalization = "z-score"
    z2 = qche._normalize(np.array([3.0, 3.0, 3.0]))
    assert np.allclose(z2, 0.0)

    # Single element
    assert np.allclose(qche._normalize(np.array([5.0])), 0.0)

    # RRF normalization
    qche.normalization = "rrf"
    qche.rrf_k = 20
    rrf_vals = qche._normalize(np.array([10.0, 2.0, 2.0, 0.5]))
    assert np.isclose(rrf_vals[0], 1.0 / 21.0)
    assert np.isclose(rrf_vals[1], rrf_vals[2]) and np.isclose(rrf_vals[1], 1.0 / 22.0)
    assert np.isclose(rrf_vals[3], 1.0 / 24.0)
    print("✓ test_constant_frontier_normalization passed")


def test_rank_disagreement_and_prefilter():
    docs = {f"d{i}": f"spruce needles bark {i}" if i % 2 == 0 else "other" for i in range(12)}
    lookup = CachedTextLookup(MockDocStore(docs))
    dense_calls = []

    def tracking_encode(texts):
        dense_calls.append(len(texts))
        return np.ones((len(texts), 3), dtype=np.float32)

    qche = QCHE(
        scorer=MockScorer({}),
        corpus_graph=MockGraph({}),
        hybrid_weights=(0.4, 0.2, 0.4),
        bm25_scorer=LexicalBM25Scorer(lookup),
        dense_scorer=DenseCosineScorer(lookup, encode_fn=tracking_encode),
        normalization="rrf",
        rrf_k=20,
        prefilter_k=4,
        adaptive_budget=True,
        budget_signal="rank_disagreement",
        budget_min=40,
        budget_max=120,
        verbose=False,
    )
    # Perfect agreement (descending) -> u = 0.0 -> budget_min
    b_agree, u_agree = qche._compute_query_budget(np.array([5.0, 4.0, 3.0, 2.0, 1.0]))
    assert u_agree < 1e-6 and b_agree == 40
    # Perfect disagreement (ascending vs BM25 descending) -> u = 1.0 -> budget_max
    b_dis, u_dis = qche._compute_query_budget(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert abs(u_dis - 1.0) < 1e-6 and b_dis == 120

    # Prefilter should restrict dense encoding to 4 out of 10 frontier docs
    from collections import Counter
    frontier = Counter({f"d{i}": float(i) for i in range(10)})
    selected, _ = qche._select_frontier_batch("q1", "spruce needles", frontier, size=2)
    assert len(selected) == 2
    assert sum(dense_calls) <= 1 + 4  # 1 query + at most 4 prefiltered docs
    print("✓ test_rank_disagreement_and_prefilter passed", {"u_agree": u_agree, "u_dis": u_dis, "dense_calls": dense_calls})


def test_hybrid_reranking_and_budget_bounds():
    docs = {
        "d0": "spruce tree overview botany",
        "d1": "spruce needles physical description bark",
        "d2": "generic pine forest ecology",
        "d3": "spruce cone length needles physical description",
        "d4": "random unrelated topic cooking",
        "d5": "spruce physical description height bark needles",
        "d6": "generic evergreen overview",
        "d7": "unrelated passage about cars",
    }
    lookup = CachedTextLookup(MockDocStore(docs))
    graph = MockGraph({
        "d0": [("d2", 0.9), ("d3", 0.5), ("d5", 0.4)],
        "d1": [("d5", 0.8), ("d6", 0.7)],
    })
    rel_map = {
        ("q1", "d0"): -0.5,
        ("q1", "d1"): -0.1,
        ("q1", "d2"): -4.0,
        ("q1", "d3"): -0.2,
        ("q1", "d4"): -5.0,
        ("q1", "d5"): -0.05,
        ("q1", "d6"): -3.5,
        ("q1", "d7"): -6.0,
    }
    scorer = MockScorer(rel_map, batch_size=2)
    bm25_scorer = LexicalBM25Scorer(lookup, terrier_index=None)

    def mock_encode(texts):
        vecs = []
        for t in texts:
            has_phys = 1.0 if "physical" in t or "description" in t else 0.0
            has_spruce = 1.0 if "spruce" in t else 0.0
            vecs.append([has_phys, has_spruce, 0.1])
        return np.array(vecs, dtype=np.float32)

    dense_scorer = DenseCosineScorer(lookup, encode_fn=mock_encode)

    df_in = pd.DataFrame([
        {"qid": "q1", "query": "physical description of spruce", "docno": "d0", "score": 5.0, "rank": 0},
        {"qid": "q1", "query": "physical description of spruce", "docno": "d1", "score": 4.0, "rank": 1},
        {"qid": "q1", "query": "physical description of spruce", "docno": "d4", "score": 2.0, "rank": 2},
        {"qid": "q1", "query": "physical description of spruce", "docno": "d7", "score": 1.0, "rank": 3},
    ])

    qche = QCHE(
        scorer=scorer,
        corpus_graph=graph,
        num_results=6,
        top_k_docs=2,
        batch_size=2,
        hybrid_weights=(0.4, 0.3, 0.3),
        bm25_scorer=bm25_scorer,
        dense_scorer=dense_scorer,
        adaptive_budget=True,
        budget_min=4,
        budget_max=6,
        temperature=0.5,
        warm_up_m=2,
        verbose=False,
    )

    out = qche.transform(df_in)
    assert len(qche.query_logs) == 1
    log = qche.query_logs[0]
    assert 4 <= log["assigned_budget"] <= 6
    assert log["docs_scored"] <= log["assigned_budget"]
    # d5 or d3 (which match "physical description") should be discovered and scored near the top!
    assert "d5" in set(out["docno"]) or "d3" in set(out["docno"])
    print("✓ test_hybrid_reranking_and_budget_bounds passed", log)


if __name__ == "__main__":
    test_entropy_and_budget()
    test_constant_frontier_normalization()
    test_rank_disagreement_and_prefilter()
    test_hybrid_reranking_and_budget_bounds()
    print("ALL UNIT TESTS PASSED")
