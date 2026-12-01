# Quam — Paper Notes

**Paper**: Quam: Adaptive Retrieval through Query Affinity Modelling  
**Authors**: Mandeep Rathee, Sean MacAvaney, Avishek Anand  
**Venue**: WSDM 2025 (18th ACM International Conference on Web Search and Data Mining)  
**DOI**: [10.1145/3701551.3703584](https://doi.org/10.1145/3701551.3703584)

---

## 1. Problem Statement

Standard retrieve-then-rerank systems (e.g., BM25 → MonoT5) first retrieve a fixed candidate set (top-100 or top-1000 from BM25), then apply a costly neural reranker. This creates a **hard recall ceiling**: a relevant passage never retrieved in stage one cannot be rescued by the reranker.

**Graph-based Adaptive Re-ranking (GAR)** (MacAvaney et al., CIKM 2022) addressed this by traversing a corpus graph — when a reranked document scores highly, its graph neighbours are added as new candidates. However, GAR's frontier selection is **not query-aware**: it prioritises neighbours based only on the reranker score of the source document, not on the relationship between the neighbour and the query's overall information need.

## 2. Core Contribution — Two Components

### 2.1 Learned Document Affinity (Laff)

- **Goal**: Predict whether two documents are likely co-relevant to the same query.
- **Training data**: Pseudo co-relevant pairs constructed from MS MARCO training queries. For each query, the top-5 reranked passages are treated as pseudo-positives; the bottom-5 BM25 passages as pseudo-negatives. All positive-negative cross-pairs become training instances.
- **Model**: BERT-base fine-tuned as a binary cross-encoder with BCEWithLogitsLoss. Input = `[CLS] text_A [SEP] text_B [SEP]`. Output = affinity probability σ(logit).
- **Application**: The trained Laff model rescores edges in a prebuilt BM25 corpus graph. The resulting **affinity graph Gₐ** has the same structure as the corpus graph Gc but with learned affinity weights instead of raw retrieval scores.
- **Practical note**: The released Laff graph (`macavaney/msmarco-passage.corpusgraph.bm25.128.laff`) is available via PyTerrier artifacts. Do **not** retrain Laff as a first step.

### 2.2 Query-Conditioned Set Affinity (SetAff)

For each unscored candidate `d` in the graph frontier, SetAff computes:

$$\text{SetAff}(d, S) = \sum_{d' \in S} P(\text{Rel}(d') \mid q) \times f(d, d')$$

Where:
- **S** = the top-s reranked documents from R₁ (the reranked output so far)
- **P(Rel(d') | q)** = softmax of the reranker scores over S, converting raw reranker outputs into a relevance probability distribution
- **f(d, d')** = Laff affinity score (edge weight from the affinity graph Gₐ) between candidate d and reference document d'

**Interpretation**: A candidate document scores highly if it has strong affinity edges to documents the reranker has already rated as relevant. This makes frontier selection **query-conditioned** (through S) rather than purely document-proximity-based.

## 3. Algorithm (Algorithm 1 from paper)

```
Input:  query q, initial ranking R₀, corpus/affinity graph G, reranker,
        budget c, batch size b, top-set size s
Output: reranked list R₁

1. scores = {}
2. res_map = [Counter(R₀), Counter()]   # [initial ranking, frontier]
3. iteration = 0

4. WHILE |scores| < c AND any res_map non-empty:
   a. this_res = res_map[iteration % 2]  # alternate initial / frontier
   b. IF this_res is empty: iteration++; continue
   c. batch = top-b documents from this_res by their current score
   d. scored_batch = reranker(batch)      # MonoT5 or TAS-B scoring
   e. scores.update(scored_batch)
   f. Remove batch docnos from all counters

   g. IF |scores| < c AND enabled:
      - R₁_so_far = all scored documents
      - S = top-s documents from R₁_so_far by reranker score
      - new_docs = documents in scored_batch that are also in S
      - FOR each doc_id in new_docs:
          * neighbours, aff_scores = G.neighbours(doc_id, return_scores=True)
          * FOR each (neighbour, aff_score):
              IF neighbour not already scored:
                  frontier[neighbour] += aff_score × softmax(S_score[doc_id])
                  # This is the SetAff accumulation: f(d,d') × P(Rel(d')|q)

   h. iteration++

5. Backfill: if |scores| < c, pad with unscored initial-ranking documents.
6. Return R₁ sorted by reranker score.
```

**Key observation**: The frontier score for a candidate *accumulates* across iterations. If a candidate is a neighbour of multiple high-scoring documents in S, its SetAff sum grows, making it more likely to be selected in the next frontier batch.

## 4. Symbols and Hyperparameters

| Symbol | Meaning | Paper Values |
|--------|---------|-------------|
| R₀ | Initial ranking from first-stage retriever (BM25) | top-1000 BM25 |
| R₁ | Reranked output list | — |
| Gc | Corpus graph (BM25-based, 128 neighbours per node) | `corpusgraph.bm25.128` |
| Gₐ | Affinity graph (Gc with Laff-reweighted edges) | `corpusgraph.bm25.128.laff` |
| c | Reranking budget (max docs scored by reranker per query) | 50, 100, 1000 |
| b | Batch size (docs scored per iteration) | 16 |
| k | Graph neighbour limit (`to_limit_k`) | 16 |
| s | Top-set size for SetAff computation | 10, 30, 300 (paired with c) |
| f(d,d') | Laff edge weight between documents d and d' | [0, 1] |
| P(Rel) | Softmax relevance probability from reranker scores | — |

**Budget / top-set pairings used in the paper:**

| Budget c | Top-set s |
|----------|-----------|
| 50 | 10 |
| 100 | 30 |
| 1000 | 300 |

## 5. Datasets

| Dataset | Corpus | Queries | Used As |
|---------|--------|---------|---------|
| MS MARCO Passage | ~8.8M passages | — | Corpus for retrieval and graph |
| TREC Deep Learning 2019 (DL19) | Same corpus | 43 queries | Validation / tuning |
| TREC Deep Learning 2020 (DL20) | Same corpus | 54 queries | Held-out test |

**Evaluation note**: DL19 is for tuning; DL20 is for final evaluation. Never tune on DL20.

## 6. Metrics

| Metric | Purpose |
|--------|---------|
| nDCG@10 | Top-10 ranking quality with graded relevance |
| nDCG@c | Ranking quality over the entire reranked budget |
| R(rel=2)@c | Recall of highly-relevant passages within the budget (relevance threshold ≥ 2) |

## 7. Baselines in `run.py`

The official `run.py` evaluates five pipelines in `pt.Experiment`:

| ID | Pipeline Name | Description |
|----|-------------|-------------|
| E1 | `{retriever}monot5.c{budget}` | BM25 → cut at budget → MonoT5 (static rerank) |
| E2 | `GAR.c{budget}` | GAR on BM25 corpus graph (Gc) |
| E3 | `QuAM.c{budget}` | Quam on BM25 corpus graph (Gc, SetAff without Laff) |
| E4 | `GAR_Laff.c{budget}` | GAR on Laff affinity graph (Gₐ) |
| E5 | `QuAM_Laff.c{budget}` | Quam on Laff affinity graph (Gₐ, full method) |

## 8. Key Results (from paper — NOT our reproduction)

> **Treat these as the authors' reported findings. Our report must use our actual run outputs.**

- Quam + Laff achieves up to **26% recall improvement** over static BM25→MonoT5 reranking.
- The SetAff component improves over GAR even on the same corpus graph (Gc).
- The Laff affinity graph further improves both GAR and Quam.
- Gains are most pronounced at **low budgets** (c=50), where candidate selection is most critical.

## 9. Limitations (noted in the paper)

- Evaluated only on MS MARCO passage collection (English, short passages).
- Requires a prebuilt corpus graph (storage and preprocessing cost).
- Laff training requires pseudo-labels from a reranker; quality depends on the reranker.
- DL19/DL20 have small query sets (43 and 54), limiting statistical significance.
- Dense retriever experiments (TCT-ColBERT) are less thoroughly explored.

## 10. Open Questions for Our Project

1. **Scope confirmation**: Is Quam the correct paper for the course, given the title mismatch with "document expansion"?
2. **Extension direction**: The handoff guide proposes QCHE (hybrid candidate scoring + adaptive budget). Is this approved?
3. **GPU availability**: MonoT5 reranking is slow on CPU — what compute resources are available?
4. **Reproduction target**: Which budget settings should we prioritise if compute is limited?
