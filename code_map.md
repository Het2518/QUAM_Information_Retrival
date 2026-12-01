# Quam Repository — Code Map

**Repository**: https://github.com/Mandeep-Rathee/quam  
**Commit**: `56364b0ca74abaf8cbf178bc24b797413102814f`  
**Cloned to**: `../quam/` (relative to `ir_project/`)

---

## 1. File Overview

| File | Lines | Purpose |
|------|-------|---------|
| `run.py` | 107 | **Entry point.** Sets up retriever, scorer, graphs, and runs `pt.Experiment` with 5 pipelines. |
| `pyterrier_quam.py` | 188 | **Core Quam implementation.** The `QUAM` class — SetAff computation, frontier management, adaptive iteration loop. |
| `gar_aff.py` | 153 | **GAR baseline.** The `GAR` class — Graph-based Adaptive Re-ranking (MacAvaney et al., CIKM 2022). |
| `laff.py` | 144 | **Laff training data creation.** Generates pseudo co-relevant document pairs from MS MARCO training queries using multi-GPU processing. |
| `train_laff.py` | 246 | **Laff model training.** Fine-tunes BERT-base for binary affinity classification. |
| `base_models.py` | 83 | **Model architectures.** `BinaryClassificationBertModel` (Laff) and `BinaryClassificationT5Model` (unused). |
| `dataset_utils.py` | 40 | **Dataset class.** `MSMARCODataset` for pairwise document encoding during Laff training. |
| `requirements.txt` | 5 | **Pinned dependencies.** pyterrier-t5, pyterrier-adaptive, pyterrier-pisa, numpy, pandas. |
| `README.md` | 127 | **Documentation.** Setup, graph download, reproduction commands, citation. |
| `appendix.pdf` | — | Paper appendix with additional tables / analysis. |

## 2. Execution Flow

```
run.py
  │
  ├── Loads retriever: PisaIndex.from_dataset('msmarco_passage').bm25()
  ├── Loads dataset:   pt.get_dataset('irds:msmarco-passage')
  ├── Builds scorer:   MonoT5ReRanker (cross-encoder) or TasB (dual-encoder)
  │                    controlled by --scorer_mode flag
  ├── Loads graphs:
  │     corpus_graph ← CorpusGraph.from_hf('macavaney/msmarco-passage.corpusgraph.bm25.128')
  │     laff_graph   ← pta.Artifact.from_hf('macavaney/msmarco-passage.corpusgraph.bm25.128.laff')
  │     Both limited to k neighbours via .to_limit_k(args.lk)
  │
  └── pt.Experiment([...5 pipelines...], topics, qrels, metrics)
        │
        ├── Pipeline 1: retriever % budget >> scorer          (static rerank)
        ├── Pipeline 2: retriever >> GAR(corpus_graph)        (GAR on Gc)
        ├── Pipeline 3: retriever >> QUAM(corpus_graph)       (Quam on Gc)
        ├── Pipeline 4: retriever >> GAR(laff_graph)          (GAR on Gₐ)
        └── Pipeline 5: retriever >> QUAM(laff_graph)         (Quam on Gₐ)
```

## 3. QUAM Class — Detailed Code Map (`pyterrier_quam.py`)

### 3.1 Constructor (`__init__`, lines 24–53)

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `scorer` | `pt.Transformer` | required | MonoT5 or TasB reranker |
| `corpus_graph` | `CorpusGraph` | required | Corpus or Laff affinity graph |
| `num_results` | `int` | 1000 | Budget c — max docs to rerank |
| `top_k_docs` | `int` | 300 | Top-set size s for SetAff |
| `batch_size` | `int` | None→16 | Batch size b |
| `backfill` | `bool` | True | Pad output with unscored initial docs |
| `enabled` | `bool` | True | If False, skip graph expansion |
| `verbose` | `bool` | True | Show progress bar |

### 3.2 Main Loop (`transform`, lines 56–146)

```python
def transform(self, df):
    for qid in queries:
        scores = {}                           # {docno: (score, iteration)}
        res_map = [Counter(initial_ranking),   # [0] = initial BM25 ranking
                   Counter()]                  # [1] = graph frontier
        r1_upto_now = {}                       # all reranked docs so far
        iteration = 0

        while |scores| < budget and any(res_map):
            # Alternate: even iterations → initial ranking, odd → frontier
            this_res = res_map[iteration % 2]
            batch = this_res.most_common(batch_size)  # ← IMPORTANT: picks by CURRENT score
            batch = scorer(batch)                      # MonoT5 reranking
            scores.update(batch)

            # Update S and frontier
            r1_upto_now.update(batch)
            S = top_k_docs from r1_upto_now            # top-s by reranker score
            new_docs = batch ∩ S                        # newly scored docs that are in S
            if new_docs:
                _update_frontier_corpus_graph(new_docs, frontier, scores, S)

            iteration++

        # Backfill unscored docs if budget not reached
```

### 3.3 SetAff Computation (`_update_frontier_corpus_graph`, lines 163–187)

This is the **core algorithmic contribution**:

```python
def _update_frontier_corpus_graph(self, scored_batch, frontier, scored_dids, S):
    # 1. Normalize S scores via softmax → relevance probabilities
    doc_ids, rel_score = zip(*S.items())
    rel_score = softmax(np.array(rel_score))    # P(Rel(d')|q)
    S = dict(zip(doc_ids, rel_score))

    # 2. For each newly scored doc that entered S:
    for doc_id in scored_batch:
        neighbors, aff_scores = self.corpus_graph.neighbours(doc_id, True)
        # aff_scores = edge weights: raw BM25 similarity (Gc) or Laff probability (Gₐ)

        # 3. For each graph neighbour:
        for neighbor, aff_score in zip(neighbors, aff_scores):
            s_doc = S[doc_id]                  # P(Rel(doc_id)|q)
            if neighbor not in scored_dids:    # skip already-scored docs
                frontier[neighbor] += aff_score * s_doc
                # SetAff accumulation: f(d, d') × P(Rel(d')|q)
                # Uses Counter's += so scores accumulate across iterations
```

**Critical details:**
- `frontier` is a `Counter`, so `+=` accumulates. A candidate neighbour of multiple S members gets a higher SetAff sum.
- `softmax` is applied to raw reranker scores (line 173), not to initial BM25 scores.
- `aff_score` comes from `corpus_graph.neighbours(doc_id, True)` — the `True` flag returns edge weights. For Gc, these are BM25-based similarities; for Gₐ, these are learned Laff probabilities.

### 3.4 Softmax Helper (line 148–150)

```python
def softmax(self, logits):
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits)
```

> ⚠️ **No numerical stability guard** (no `logits - max(logits)`). This can overflow for large reranker scores. Worth checking if MonoT5 scores are bounded.

## 4. GAR Class — Code Map (`gar_aff.py`)

GAR is structurally similar to QUAM but with a **simpler frontier update**:

```python
def _update_frontier(self, scored_batch, frontier, frontier_data, scored_dids):
    for score, did in sorted(batch, reverse=True):
        if len(frontier) < remaining_budget or score >= frontier_data['minscore']:
            neighbors = self.corpus_graph.neighbours(did)  # no edge weights!
            for target_did in neighbors:
                if target_did not in scored_dids:
                    if target_did not in frontier or score > frontier[target_did]:
                        frontier[target_did] = score       # source doc's score, not SetAff
```

**Key difference from QUAM:**
- GAR assigns neighbour scores based on the **source document's reranker score** only.
- GAR does **not** use edge weights (no affinity signal).
- GAR **replaces** (max) rather than **accumulates** (sum) frontier scores.
- GAR uses a pruning heuristic (`minscore`) to avoid frontier bloat.

## 5. Laff Training Pipeline

```
laff.py (data creation)         train_laff.py (model training)
        │                                │
        ├── Load MS MARCO train queries   ├── Load pseudo-labeled pairs
        ├── Sample 50k queries            ├── BERT-base + BinaryClassification head
        ├── For each query:               ├── BCEWithLogitsLoss
        │   ├── BM25 retrieve top-100     ├── 5 epochs, lr=3e-7
        │   ├── MonoT5 rerank             ├── Gradient clipping (max_norm=2.0)
        │   ├── Top-5 reranked = pseudo+  ├── Linear LR schedule with warmup
        │   └── Bottom-5 BM25 = pseudo-   └── Save → bert-base-laff.pth
        └── Save to data/laff_train_data/
```

## 6. CLI Arguments (`run.py`)

| Flag | Default | Actual Effect |
|------|---------|---------------|
| `--budget` | 100 | Budget c — controls `num_results` for all 5 pipelines |
| `--s` | 30 | Top-set size for QUAM's `top_k_docs` |
| `--batch` | 16 | Batch size b for all pipelines |
| `--lk` | 16 | Graph neighbour limit k (`to_limit_k`) |
| `--dl_type` | 19 | TREC DL year: 19 or 20 |
| `--verbose` | False | Show progress bars |
| `--scorer_mode` | `'cross'` | `'cross'` = MonoT5, else = TAS-B |
| `--seed` | 1234 | Random seed |
| `--retriever` | `'bm25'` | ⚠️ Only affects **naming**, not actual retriever (always BM25 PisaIndex) |
| `--graph_name` | `'gbm25'` | ⚠️ Only affects **save path**, not actual graph (always loads both Gc and Gₐ) |
| `--ret_scorer` | `'bm25'` | ⚠️ Appears unused in current code |

> ⚠️ **Important**: `--retriever` and `--graph_name` only change labels / output paths. They do NOT switch the actual retriever or graph. The code always uses BM25 PisaIndex and always loads both corpus and Laff graphs.

## 7. Output / Save Behaviour

- Runs are saved under `saved_pyterrier_runs/{graph_name}/dl{dl_type}/{retriever}/`
- `save_mode='reuse'` means PyTerrier skips re-computation if a saved run exists at the same path.
- **Pitfall**: After modifying code, the runner may still reuse old outputs. Either:
  - Delete the saved run, or
  - Change `save_dir` to a new path, or
  - Comment out `save_dir` and `save_mode`

## 8. Pre-saved Runs in Repository

The repo ships saved runs for all budget/graph/retriever combinations:

```
saved_pyterrier_runs/
├── gbm25/           # BM25 corpus graph experiments
│   ├── dl19/bm25/   # DL19 with BM25 retriever
│   └── dl20/bm25/   # DL20 with BM25 retriever
├── gtcthnp/          # TCT-ColBERT corpus graph experiments
│   ├── dl19/bm25/   # DL19 with BM25 retriever + TCT graph
│   ├── dl19/tct/    # DL19 with TCT retriever
│   ├── dl20/bm25/
│   └── dl20/tct/
└── *.cache.dl{19,20}.res  # MonoT5 scorer caches
```

Each `.res.gz` contains the TREC-format run output for one pipeline at one budget.

## 9. External Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `pyterrier-t5` | 0.0.1 | MonoT5 reranker |
| `pyterrier-adaptive` | 0.1.0 | CorpusGraph class |
| `pyterrier-pisa` | 0.0.6 | PisaIndex for BM25 |
| `numpy` | 1.26.4 | Numerical operations |
| `pandas` | 1.4.2 | DataFrame operations |
| `pyterrier` | (not pinned) | Core IR framework |
| `pyterrier-alpha` | (not pinned) | Artifact loading from HuggingFace |
| `pyterrier-dr` | (not pinned) | TAS-B dense retriever (dual-encoder mode) |
| `ir-datasets` | (not pinned) | MS MARCO / TREC DL datasets |
| `transformers` | (not pinned) | BERT, T5 models |
| `torch` | (not pinned) | PyTorch backend |
