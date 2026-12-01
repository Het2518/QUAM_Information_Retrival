"""
qche.py — Query-Confidence-Guided Hybrid Expansion (QCHE)
==========================================================
Course-project extension of Quam (WSDM 2025).

Components implemented without modifying the original QUAM class:
  A. Hybrid frontier candidate scoring:
     H(q, d, S) = λ₁·Norm(SetAff(d, S)) + λ₂·Norm(BM25(q, d)) + λ₃·Norm(Cos(e(q), e(d)))
  B. Confidence-aware per-query budget allocation:
     u(q) = -Σ pᵢ·log(pᵢ) / log(m),  pᵢ = softmax(sᵢ / T)
     c(q) = clip(c_min + u(q)·(c_max - c_min), c_min, c_max)
"""

from collections import Counter
import math
import re
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import ir_datasets
import numpy as np
import pandas as pd
import pyterrier as pt
from scipy import stats
import torch

logger = ir_datasets.log.easy()
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class CachedTextLookup:
    """Fast persistent docstore text lookup with in-memory LRU-style dict cache."""

    def __init__(self, doc_store, cache_limit: int = 200_000):
        self.doc_store = doc_store
        self.cache_limit = cache_limit
        self._cache: Dict[str, str] = {}

    def get_text(self, docno: str) -> str:
        docno = str(docno)
        txt = self._cache.get(docno)
        if txt is not None:
            return txt
        doc = self.doc_store.get(docno)
        txt = doc.text if doc is not None else ""
        if len(self._cache) >= self.cache_limit:
            self._cache.clear()
        self._cache[docno] = txt
        return txt

    def get_texts(self, docnos: Sequence[str]) -> List[str]:
        return [self.get_text(d) for d in docnos]


class FastTextTransformer(pt.Transformer):
    """Drop-in replacement for pt.text.get_text that keeps doc_store open."""

    def __init__(self, text_lookup: CachedTextLookup, field: str = "text"):
        self.text_lookup = text_lookup
        self.field = field

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) == 0:
            out = df.copy()
            out[self.field] = []
            return out
        out = df.copy()
        out[self.field] = self.text_lookup.get_texts(out["docno"].astype(str).tolist())
        return out


class LexicalBM25Scorer:
    """
    Fast query-candidate BM25 scorer over candidate passage texts.
    Uses corpus IDF statistics (N, avgdl, df_t) when a Terrier index is supplied,
    or falls back to uniform IDF if no index is supplied (e.g. unit tests).
    Caches scores by (qid, docno) across frontier iterations.
    """

    def __init__(
        self,
        text_lookup: CachedTextLookup,
        terrier_index=None,
        k1: float = 1.2,
        b: float = 0.75,
    ):
        self.text_lookup = text_lookup
        self.k1 = k1
        self.b = b
        self._lexicon = None
        self._N = 8_841_823.0
        self._avgdl = 56.0
        self._stemmer = None

        if terrier_index is not None:
            try:
                stats = terrier_index.getCollectionStatistics()
                self._N = float(stats.getNumberOfDocuments())
                self._avgdl = float(stats.getAverageDocumentLength())
                self._lexicon = terrier_index.getLexicon()
                # Use Terrier's PorterStemmer if available so terms match the index lexicon
                from jnius import autoclass
                self._stemmer = autoclass("org.terrier.terms.PorterStemmer")()
            except Exception:
                self._lexicon = None

        self._q_cache: Dict[str, Tuple[List[str], Dict[str, float]]] = {}
        self._score_cache: Dict[Tuple[str, str], float] = {}

    def _tokenize(self, text: str) -> List[str]:
        tokens = _TOKEN_RE.findall(text.lower())
        if self._stemmer is not None:
            return [self._stemmer.stem(t) for t in tokens]
        return tokens

    def _get_query_idfs(self, qid: str, query: str) -> Tuple[List[str], Dict[str, float]]:
        cached = self._q_cache.get(qid)
        if cached is not None:
            return cached

        q_terms = self._tokenize(query)
        idfs: Dict[str, float] = {}
        for t in set(q_terms):
            if self._lexicon is not None:
                entry = self._lexicon.getLexiconEntry(t)
                df_t = float(entry.getDocumentFrequency()) if entry is not None else 0.0
                # Robertson-Sparck Jones / Lucene BM25 IDF (non-negative)
                idf = math.log(1.0 + (self._N - df_t + 0.5) / (df_t + 0.5))
            else:
                idf = 1.0
            idfs[t] = idf

        res = (list(set(q_terms)), idfs)
        self._q_cache[qid] = res
        return res

    def score_batch(self, qid: str, query: str, docnos: Sequence[str]) -> np.ndarray:
        if len(docnos) == 0:
            return np.array([], dtype=np.float32)

        q_terms, idfs = self._get_query_idfs(str(qid), query)
        out = np.zeros(len(docnos), dtype=np.float32)
        missing_idx = []
        missing_docnos = []

        for i, d in enumerate(docnos):
            key = (str(qid), str(d))
            val = self._score_cache.get(key)
            if val is not None:
                out[i] = val
            else:
                missing_idx.append(i)
                missing_docnos.append(str(d))

        if missing_docnos:
            texts = self.text_lookup.get_texts(missing_docnos)
            for idx, d, txt in zip(missing_idx, missing_docnos, texts):
                doc_tokens = self._tokenize(txt)
                dl = max(len(doc_tokens), 1)
                tf_counts = Counter(doc_tokens)
                score = 0.0
                norm = 1.0 - self.b + self.b * (dl / self._avgdl)
                for qt in q_terms:
                    tf = tf_counts.get(qt, 0)
                    if tf > 0:
                        score += idfs[qt] * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
                self._score_cache[(str(qid), d)] = float(score)
                out[idx] = float(score)

        return out


class DenseCosineScorer:
    """
    Dense semantic query-candidate cosine similarity scorer with docno embedding cache.
    """

    def __init__(
        self,
        text_lookup: CachedTextLookup,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str = "cuda",
        batch_size: int = 64,
        use_fp16: bool = True,
        encode_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    ):
        self.text_lookup = text_lookup
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.use_fp16 = use_fp16
        self._encode_fn = encode_fn
        self._model = None

        self._q_emb: Dict[str, np.ndarray] = {}
        self._d_emb: Dict[str, np.ndarray] = {}
        self._score_cache: Dict[Tuple[str, str], float] = {}

    def _ensure_model(self):
        if self._encode_fn is not None:
            return
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)

    def _encode(self, texts: List[str]) -> np.ndarray:
        if self._encode_fn is not None:
            embs = self._encode_fn(texts)
        else:
            self._ensure_model()
            if self.use_fp16 and str(self.device).startswith("cuda") and torch.cuda.is_available():
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    embs = self._model.encode(
                        texts,
                        batch_size=self.batch_size,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    )
            else:
                embs = self._model.encode(
                    texts,
                    batch_size=self.batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
        # Ensure L2 normalization
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return (embs / norms).astype(np.float32)

    def score_batch(self, qid: str, query: str, docnos: Sequence[str]) -> np.ndarray:
        if len(docnos) == 0:
            return np.array([], dtype=np.float32)

        qid = str(qid)
        q_vec = self._q_emb.get(qid)
        if q_vec is None:
            q_vec = self._encode([query])[0]
            self._q_emb[qid] = q_vec

        out = np.zeros(len(docnos), dtype=np.float32)
        uncached_docnos = []
        missing_score_indices = []
        missing_score_docnos = []

        for i, d in enumerate(docnos):
            d = str(d)
            cached_s = self._score_cache.get((qid, d))
            if cached_s is not None:
                out[i] = cached_s
            else:
                missing_score_indices.append(i)
                missing_score_docnos.append(d)
                if d not in self._d_emb:
                    uncached_docnos.append(d)

        if uncached_docnos:
            # Deduplicate preserving order
            uniq_uncached = list(dict.fromkeys(uncached_docnos))
            texts = self.text_lookup.get_texts(uniq_uncached)
            embs = self._encode(texts)
            for d, vec in zip(uniq_uncached, embs):
                self._d_emb[d] = vec

        if missing_score_docnos:
            d_mat = np.stack([self._d_emb[d] for d in missing_score_docnos], axis=0)
            cos_scores = d_mat @ q_vec
            for idx, d, sc in zip(missing_score_indices, missing_score_docnos, cos_scores):
                val = float(sc)
                self._score_cache[(qid, d)] = val
                out[idx] = val

        return out


class QCHE(pt.Transformer):
    """
    Query-Confidence-Guided Hybrid Expansion (QCHE).

    Extends QUAM with:
      A. Hybrid frontier candidate scoring (SetAff + BM25 + Dense cosine)
      B. Confidence-aware per-query budget allocation

    Required input columns: ['qid', 'query', 'docno', 'score', 'rank']
    Output columns: ['qid', 'query', 'docno', 'score', 'rank', 'iteration']
    """

    def __init__(
        self,
        scorer: pt.Transformer,
        corpus_graph: "CorpusGraph",
        num_results: int = 100,
        top_k_docs: int = 30,
        batch_size: Optional[int] = None,
        backfill: bool = True,
        enabled: bool = True,
        verbose: bool = True,
        # Component A: Hybrid frontier scoring
        hybrid_weights: Tuple[float, float, float] = (1.0, 0.0, 0.0),
        bm25_scorer: Optional[LexicalBM25Scorer] = None,
        dense_scorer: Optional[DenseCosineScorer] = None,
        normalization: str = "min-max",
        rrf_k: int = 20,
        prefilter_k: Optional[int] = None,
        # Component B: Confidence-aware budget allocation
        adaptive_budget: bool = False,
        budget_signal: str = "entropy",
        budget_min: int = 30,
        budget_max: int = 150,
        temperature: float = 0.25,
        warm_up_m: Optional[int] = None,
    ):
        self.scorer = scorer
        self.corpus_graph = corpus_graph
        self.num_results = num_results
        self.top_k_docs = top_k_docs
        if batch_size is None:
            batch_size = getattr(scorer, "batch_size", 16)
        self.batch_size = batch_size
        self.backfill = backfill
        self.enabled = enabled
        self.verbose = verbose

        self.hybrid_weights = tuple(float(w) for w in hybrid_weights)
        if len(self.hybrid_weights) != 3 or any(w < 0 for w in self.hybrid_weights):
            raise ValueError(f"hybrid_weights must be 3 non-negative floats, got {hybrid_weights}")
        self.bm25_scorer = bm25_scorer
        self.dense_scorer = dense_scorer
        if normalization not in ("min-max", "z-score", "rrf"):
            raise ValueError(f"Unsupported normalization: {normalization}")
        self.normalization = normalization
        self.rrf_k = int(rrf_k)
        self.prefilter_k = int(prefilter_k) if prefilter_k is not None else None

        self.adaptive_budget = adaptive_budget
        if budget_signal not in ("entropy", "rank_disagreement"):
            raise ValueError(f"Unsupported budget_signal: {budget_signal}")
        self.budget_signal = budget_signal
        self.budget_min = int(budget_min)
        self.budget_max = int(budget_max)
        self.temperature = float(temperature)
        self.warm_up_m = int(warm_up_m) if warm_up_m is not None else int(self.batch_size)

        self.query_logs: List[Dict] = []

    def softmax(self, logits: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        arr = np.asarray(logits, dtype=np.float64)
        if len(arr) == 0:
            return arr
        shifted = arr - np.max(arr)
        exp_logits = np.exp(shifted)
        return exp_logits / np.sum(exp_logits)

    def _compute_entropy(self, scores: np.ndarray) -> float:
        """
        Compute normalized entropy u(q) in [0, 1] over warm-up reranker scores.
        Higher u(q) => flatter / more uncertain score distribution.
        """
        arr = np.asarray(scores, dtype=np.float64)
        m = len(arr)
        if m <= 1:
            return 1.0
        probs = self.softmax(arr / max(self.temperature, 1e-6))
        probs = np.clip(probs, 1e-12, 1.0)
        entropy = -np.sum(probs * np.log(probs))
        return float(np.clip(entropy / math.log(m), 0.0, 1.0))

    def _compute_rank_disagreement(self, warm_up_scores: np.ndarray) -> float:
        """
        Compute normalized rank disagreement u(q) in [0, 1] between the initial
        BM25 ordering [0, 1, ..., m-1] and the MonoT5 warm-up scores:
        u(q) = (1 - Spearman(bm25_order, monot5_order)) / 2.
        High u(q) => BM25 and MonoT5 disagree => more graph exploration needed.
        """
        arr = np.asarray(warm_up_scores, dtype=np.float64)
        m = len(arr)
        if m <= 2:
            return 0.5
        if np.std(arr) < 1e-12:
            return 1.0
        # Initial batch is ordered best-to-worst BM25 (ranks 0..m-1 -> descending scores m..1)
        bm25_order = np.arange(m, 0, -1, dtype=np.float64)
        rho, _ = stats.spearmanr(bm25_order, arr)
        if np.isnan(rho):
            return 0.5
        return float(np.clip((1.0 - rho) / 2.0, 0.0, 1.0))

    def _compute_query_budget(self, warm_up_scores: np.ndarray) -> Tuple[int, float]:
        if self.budget_signal == "rank_disagreement":
            u = self._compute_rank_disagreement(warm_up_scores)
        else:
            u = self._compute_entropy(warm_up_scores)
        raw_budget = self.budget_min + u * (self.budget_max - self.budget_min)
        budget = int(round(np.clip(raw_budget, self.budget_min, self.budget_max)))
        return budget, u

    def _normalize(self, values: np.ndarray) -> np.ndarray:
        """Safely normalize frontier scores across current candidates."""
        arr = np.asarray(values, dtype=np.float64)
        if len(arr) <= 1:
            return np.zeros_like(arr)
        if self.normalization == "rrf":
            # 1-based rank (1 = highest score) using min rank for ties
            ranks = stats.rankdata(-arr, method="min")
            return 1.0 / (self.rrf_k + ranks)
        if self.normalization == "min-max":
            vmin = np.min(arr)
            vmax = np.max(arr)
            span = vmax - vmin
            if span > 1e-10:
                return (arr - vmin) / span
            return np.zeros_like(arr)
        else:  # z-score
            std = np.std(arr)
            if std > 1e-10:
                return (arr - np.mean(arr)) / std
            return np.zeros_like(arr)

    def _select_frontier_batch(
        self,
        qid: str,
        query: str,
        frontier: Counter,
        size: int,
    ) -> Tuple[List[Tuple[str, float]], Dict[str, float]]:
        """
        Select `size` candidates from `frontier` using hybrid score H(q, d, S).
        When prefilter_k is set and w3 > 0, pre-ranks using fast (SetAff + BM25)
        and encodes only the top prefilter_k candidates with the dense model.
        """
        w1, w2, w3 = self.hybrid_weights
        if w2 == 0.0 and w3 == 0.0:
            selected = frontier.most_common(size)
            vals = np.array([v for _, v in selected], dtype=np.float64)
            diag = {
                "mean_setaff": float(np.mean(vals)) if len(vals) else 0.0,
                "mean_bm25": 0.0,
                "mean_dense": 0.0,
            }
            return selected, diag

        cands = list(frontier.keys())
        setaff_raw = np.array([frontier[d] for d in cands], dtype=np.float64)

        if w2 > 0.0:
            if self.bm25_scorer is None:
                raise RuntimeError("hybrid_weights[1] > 0 requires bm25_scorer")
            bm25_raw = self.bm25_scorer.score_batch(qid, query, cands)
        else:
            bm25_raw = np.zeros_like(setaff_raw)

        # Optional fast two-stage prefiltering before dense GPU encoding
        if w3 > 0.0 and self.prefilter_k is not None and len(cands) > max(self.prefilter_k, size):
            keep_k = max(self.prefilter_k, size)
            n_sa = self._normalize(setaff_raw) if w1 > 0.0 else np.zeros_like(setaff_raw)
            n_bm = self._normalize(bm25_raw) if w2 > 0.0 else np.zeros_like(setaff_raw)
            fast_denom = max(w1 + w2, 1e-12)
            fast_score = (w1 * n_sa + w2 * n_bm) / fast_denom
            keep_idx = np.argsort(-fast_score, kind="mergesort")[:keep_k]
            cands = [cands[i] for i in keep_idx]
            setaff_raw = setaff_raw[keep_idx]
            bm25_raw = bm25_raw[keep_idx]

        norm_setaff = self._normalize(setaff_raw) if w1 > 0.0 else np.zeros_like(setaff_raw)
        norm_bm25 = self._normalize(bm25_raw) if w2 > 0.0 else np.zeros_like(setaff_raw)

        if w3 > 0.0:
            if self.dense_scorer is None:
                raise RuntimeError("hybrid_weights[2] > 0 requires dense_scorer")
            dense_raw = self.dense_scorer.score_batch(qid, query, cands)
            norm_dense = self._normalize(dense_raw)
        else:
            dense_raw = np.zeros_like(setaff_raw)
            norm_dense = np.zeros_like(setaff_raw)

        hybrid_scores = w1 * norm_setaff + w2 * norm_bm25 + w3 * norm_dense
        top_idx = np.argsort(-hybrid_scores, kind="mergesort")[:size]

        selected = [(cands[i], float(hybrid_scores[i])) for i in top_idx]
        diag = {
            "mean_setaff": float(np.mean(setaff_raw[top_idx])) if len(top_idx) else 0.0,
            "mean_bm25": float(np.mean(bm25_raw[top_idx])) if len(top_idx) else 0.0,
            "mean_dense": float(np.mean(dense_raw[top_idx])) if len(top_idx) else 0.0,
        }
        return selected, diag

    def _drop_docnos_from_counters(self, docnos, counters):
        for docno in docnos:
            for c in counters:
                del c[docno]

    def _update_frontier_corpus_graph(self, scored_batch, frontier, scored_dids, S):
        """Accumulate SetAff scores into `frontier` (same semantics as QUAM)."""
        if not S or not scored_batch:
            return
        doc_ids, rel_score = zip(*S.items())
        rel_probs = self.softmax(np.array(rel_score, dtype=np.float64))
        S_norm = dict(zip(doc_ids, rel_probs))

        for doc_id in scored_batch:
            neighbors, aff_scores = self.corpus_graph.neighbours(doc_id, True)
            s_doc = S_norm[doc_id]
            for neighbor, aff_score in zip(neighbors, aff_scores):
                if neighbor not in scored_dids:
                    frontier[neighbor] += float(aff_score) * float(s_doc)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.query_logs = []
        if len(df) == 0:
            return pd.DataFrame(columns=["qid", "query", "docno", "rank", "score", "iteration"])

        result = {"qid": [], "query": [], "docno": [], "rank": [], "score": [], "iteration": []}

        grouped = dict(iter(df.groupby(by="qid", sort=False)))
        qids = list(grouped.keys())
        if self.verbose:
            qids = logger.pbar(qids, desc="QCHE adaptive re-ranking", unit="query")

        for qid in qids:
            q_start = time.perf_counter()
            qdf = grouped[qid]
            query = qdf["query"].iloc[0]

            scores: Dict[str, Tuple[float, int]] = {}
            res_map = [Counter(dict(zip(qdf.docno, qdf.score)))]
            if self.enabled:
                res_map.append(Counter())  # SetAff frontier

            r1_upto_now: Dict[str, float] = {}
            iteration = 0
            query_budget = self.num_results
            u_q = None
            warm_up_stats = {}
            batch_diags: List[Dict[str, float]] = []

            while len(scores) < query_budget and any(r for r in res_map):
                pool_idx = iteration % len(res_map)
                this_res = res_map[pool_idx]
                if len(this_res) == 0:
                    iteration += 1
                    continue

                if iteration == 0 and self.adaptive_budget:
                    size = min(self.warm_up_m, max(self.budget_max, self.num_results), len(this_res))
                else:
                    size = min(self.batch_size, query_budget - len(scores))

                if pool_idx == 1:
                    batch_pairs, diag = self._select_frontier_batch(str(qid), query, this_res, size)
                    batch_diags.append(diag)
                else:
                    batch_pairs = this_res.most_common(size)

                batch = pd.DataFrame(batch_pairs, columns=["docno", "score"])
                batch["qid"] = qid
                batch["query"] = query

                batch = self.scorer(batch)

                scores.update({k: (float(s), iteration) for k, s in zip(batch.docno, batch.score)})
                self._drop_docnos_from_counters(batch.docno, res_map)

                # Component B: compute confidence-based budget once after warm-up batch
                if iteration == 0 and self.adaptive_budget:
                    wu_scores = batch["score"].to_numpy(dtype=np.float64)
                    query_budget, u_q = self._compute_query_budget(wu_scores)
                    warm_up_stats = {
                        "wu_min": float(np.min(wu_scores)) if len(wu_scores) else 0.0,
                        "wu_max": float(np.max(wu_scores)) if len(wu_scores) else 0.0,
                        "wu_std": float(np.std(wu_scores)) if len(wu_scores) else 0.0,
                    }

                if len(scores) < query_budget and self.enabled:
                    r1_upto_now.update({k: float(s) for k, s in zip(batch.docno, batch.score)})
                    S = dict(Counter(r1_upto_now).most_common(self.top_k_docs))
                    new_docs = set(batch.docno).intersection(S)
                    if new_docs:
                        self._update_frontier_corpus_graph(new_docs, res_map[1], scores, S)

                iteration += 1

            docs_scored = len(scores)
            result["qid"].append(np.full(docs_scored, qid))
            result["query"].append(np.full(docs_scored, query))
            result["rank"].append(np.arange(docs_scored))
            for did, (sc, it) in Counter(scores).most_common():
                result["docno"].append(did)
                result["score"].append(sc)
                result["iteration"].append(it)

            # Backfill unscored items from initial retrieval up to query_budget
            if self.backfill and docs_scored < query_budget:
                last_score = result["score"][-1] if result["score"] else 0.0
                count = min(query_budget - docs_scored, len(res_map[0]))
                if count > 0:
                    result["qid"].append(np.full(count, qid))
                    result["query"].append(np.full(count, query))
                    result["rank"].append(np.arange(docs_scored, docs_scored + count))
                    for i, (did, _) in enumerate(res_map[0].most_common()):
                        if i >= count:
                            break
                        result["docno"].append(did)
                        result["score"].append(last_score - 1 - i)
                        result["iteration"].append(-1)

            q_latency_ms = (time.perf_counter() - q_start) * 1000.0
            self.query_logs.append({
                "qid": str(qid),
                "query": query,
                "hybrid_weights": str(self.hybrid_weights),
                "adaptive_budget": self.adaptive_budget,
                "entropy_u": round(u_q, 4) if u_q is not None else np.nan,
                "assigned_budget": int(query_budget),
                "docs_scored": int(docs_scored),
                "frontier_remaining": int(len(res_map[1])),
                "latency_ms": round(q_latency_ms, 2),
                "mean_setaff": round(float(np.mean([d["mean_setaff"] for d in batch_diags])), 4) if batch_diags else 0.0,
                "mean_bm25": round(float(np.mean([d["mean_bm25"] for d in batch_diags])), 4) if batch_diags else 0.0,
                "mean_dense": round(float(np.mean([d["mean_dense"] for d in batch_diags])), 4) if batch_diags else 0.0,
                **warm_up_stats,
            })

        return pd.DataFrame({
            "qid": np.concatenate(result["qid"]),
            "query": np.concatenate(result["query"]),
            "docno": result["docno"],
            "rank": np.concatenate(result["rank"]),
            "score": result["score"],
            "iteration": result["iteration"],
        })
