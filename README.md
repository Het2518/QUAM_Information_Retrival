# QUAM_Information_Retrival

> **Adaptive Information Retrieval with Query-Aware Graph Expansion**  
> Reproduction and Controlled Extension (**QCHE v1 & v2**) of **Quam: Adaptive Retrieval through Query Affinity Modelling** (WSDM 2025)

[![Paper](https://img.shields.io/badge/Paper-WSDM%202025-blue)](https://doi.org/10.1145/3701551.3703584)
[![Official Repo](https://img.shields.io/badge/Official%20Code-Mandeep--Rathee%2Fquam-black)](https://github.com/Mandeep-Rathee/quam)
[![GPU](https://img.shields.io/badge/Hardware-RTX%203050%204GB%20CUDA-76B900)](environment/setup_log.txt)

---

## Quick Links

- **Paper Summary & Symbols**: [paper_notes.md](paper_notes.md)
- **Repository Code Map**: [code_map.md](code_map.md)
- **Baseline Validation (DL19 & DL20 vs. Authors)**: [analysis/reproduction_notes.md](analysis/reproduction_notes.md)
- **DL19 Query-Level Failure Analysis**: [analysis/failure_cases.md](analysis/failure_cases.md) | [analysis/query_analysis.csv](analysis/query_analysis.csv)
- **Extension Implementation (QCHE v1 & v2)**: [src/qche/qche.py](src/qche/qche.py)
- **Results Tables**: [baseline_results.csv](results/baseline_results.csv) | [final_metrics.csv](results/final_metrics.csv) | [latency.csv](results/latency.csv)
- **Project Report (IEEE Conference PDF & LaTeX Source)**: [report/Quam_IR_Project_Report.pdf](report/Quam_IR_Project_Report.pdf) | [main.tex](report/ieee_paper/main.tex) | [references.bib](report/ieee_paper/references.bib) | [Quam_QCHE_IEEE_Paper.pdf](report/ieee_paper/Quam_QCHE_IEEE_Paper.pdf)
- **Presentation Deck (10 Slides)**: [presentation/final_results.pptx](presentation/final_results.pptx)

---

## 1. Overview & Motivation

Standard retrieve-then-rerank pipelines (`BM25 → MonoT5`) suffer from a **hard recall ceiling**: any relevant passage missed in stage one can never be rescued by the reranker. **Quam** (Rathee, MacAvaney, and Anand, WSDM 2025) mitigates this by alternating reranker batches between the initial ranking $R_0$ and a corpus/affinity graph frontier $F$ scored by **SetAff**:

$$\text{SetAff}(d, S) = \sum_{d' \in S} P(\text{Rel}(d') \mid q) \cdot f(d, d')$$

where $f(d, d')$ is the learned document-pair affinity (**Laff**) and $S$ is the current top-$s$ reranked set.

### Gap Diagnosed in DL19 Failure Analysis
Inspecting all 43 DL19 queries ([analysis/failure_cases.md](analysis/failure_cases.md)) showed that `QuAM + Laff` improved **30/43** queries at $c=100$, but hurt **5** queries (`121` relevant passages displaced) due to **aspect drift**: once candidates enter the graph frontier, `SetAff` ranks them purely by document-to-document similarity to $S$, ignoring direct alignment with the original query $q$ (e.g., *"what is physical description of spruce"* dropped `0.240 → 0.120` by drifting into general taxonomy passages).

---

## 2. What We Added: QCHE (v1 & v2)

Keeping the official `QUAM` and `GAR` implementations untouched in [src/original_quam/](src/original_quam/), we built **QCHE (Query-Confidence-Guided Hybrid Expansion)** in [src/qche/qche.py](src/qche/qche.py):

### Component A — Query-Anchored Hybrid Frontier Selection
Combines graph affinity with direct lexical (`BM25`) and dense semantic (`BAAI/bge-small-en-v1.5`) query-candidate relevance:
- **QCHE v1 (`min-max`)**:
  $$H(q, d, S) = \lambda_1 \cdot \text{Norm}(\text{SetAff}(d, S)) + \lambda_2 \cdot \text{Norm}(\text{BM25}(q, d)) + \lambda_3 \cdot \text{Norm}(\text{Cos}(e(q), e(d)))$$
- **QCHE v2 (`RRF` + `FP16` + optional Top-K Pre-filter)**:
  Replaces scale-sensitive `min-max` with **Reciprocal Rank Fusion** ($1 / (k_{\text{rrf}} + \text{rank}_m(d))$, $k_{\text{rrf}}=10$) and FP16 GPU encoding (`torch.amp.autocast`), with optional `prefilter_k=64` fast pre-ranking to cut dense encoding latency.

### Component B — Per-Query Adaptive Budget Allocation
- **v1 (`entropy`)**: Normalized softmax entropy $u(q)$ over warm-up MonoT5 scores ($m=16$).
- **v2 (`rank_disagreement`)**: Spearman rank disagreement $u(q) = (1 - \rho(\text{BM25}_{1:m}, \text{MonoT5}_{1:m})) / 2$, allocating larger budgets when lexical and neural rankings disagree.

> **Strict Validation Discipline**: All weights, normalization choices, temperatures, and budget bounds were tuned **strictly on TREC DL19 (43 queries)** and frozen in [configs/](configs/) before touching **held-out TREC DL20 (54 queries)**.

---

## 3. Main Results

### 3.1 Baseline Reproduction Across Budgets (Fresh RTX 3050 Runs)

| Dataset | Budget $c$ ($s$) | `BM25→MonoT5` `R@c` | `GAR` ($G_c$) `R@c` | `QuAM` ($G_c$) `R@c` | `GAR+Laff` ($G_a$) `R@c` | `QuAM+Laff` ($G_a$) `R@c` |
|---|---|---|---|---|---|---|
| **DL19** | 50 (10) | 0.3893 | 0.4173 | 0.4392 | 0.4447 | **0.4605** |
| **DL19** | 100 (30) | 0.4884 | 0.5393 | 0.5504 | 0.5930 | **0.5935** |
| **DL19** | 1000 (300) | 0.7553 | 0.8363 | 0.8369 | 0.8699 | **0.8738** |
| **DL20** | 50 (10) | 0.4598 | 0.4775 | 0.4982 | 0.5299 | **0.5373** |
| **DL20** | 100 (30) | 0.5653 | 0.5965 | 0.6032 | 0.6458 | **0.6589** |
| **DL20** | 1000 (300) | 0.7887 | 0.8652 | 0.8662 | 0.8790 | **0.8824** |

### 3.2 Paper (`QuAM + Laff`) vs. QCHE v1 vs. QCHE v2 (`c = 100`, Uncached RTX 3050)

| Dataset | Method | Avg Docs | `nDCG@10` | `nDCG@100` | `R(rel=2)@100` | Latency (ms/q) |
|---|---|---|---|---|---|---|
| **DL19** | `BM25→MonoT5` (static) | 97.79 | 0.6990 | 0.5633 | 0.4884 | 1296.2 |
| **DL19** | `A_QuAM_Laff` (Paper) | 100.00 | 0.7277 | 0.6396 | 0.5935 | 1488.5 |
| **DL19** | `D_Hybrid_v1` (Min-Max) | 100.00 | 0.7210 | 0.6556 | 0.6226 (`t-p=0.0009`) | 2196.1 |
| **DL19** | `G_RRF_Fast64_v2` (RRF+Top64+FP16) | 100.00 | **0.7288** | 0.6669 | 0.6312 (`t-p=0.0012`) | **1652.1** |
| **DL19** | **`G2_RRF_Full_v2` (RRF Full+FP16)** | 100.00 | 0.7268 | **0.6703** | **0.6380** (`t-p=0.0003`) | 1982.5 |
| **DL19** | `H_RRF_Disagree_v2` (Rank-Disagree) | 99.98 | 0.7288 | 0.6649 | 0.6300 (`t-p=0.0017`) | 1894.1 |
| **DL20** | `BM25→MonoT5` (static) | 96.83 | 0.6701 | 0.5636 | 0.5653 | 1321.4 |
| **DL20** | `A_QuAM_Laff` (Paper) | 98.15 | 0.7027 | 0.6358 | 0.6589 | 1781.0 |
| **DL20** | `D_Hybrid_v1` (Min-Max) | 98.15 | **0.7090** | 0.6438 | 0.6754 (`W-p=0.0447`) | 2005.7 |
| **DL20** | `G_RRF_Fast64_v2` (RRF+Top64+FP16) | 98.15 | 0.7016 | 0.6422 | 0.6670 | **1615.5** |
| **DL20** | **`G2_RRF_Full_v2` (RRF Full+FP16)** | 98.15 | 0.7070 | **0.6529** | **0.6982** (`t-p=0.0297`) | 1805.6 |
| **DL20** | `H_RRF_Disagree_v2` (Rank-Disagree) | 97.20 | 0.7014 | 0.6413 | 0.6660 | 1601.4 |

### Key Visuals

![Paper Baseline vs QCHE v1 vs QCHE v2](figures/v1_vs_v2_comparison.png)

![Recall vs Budget across DL19 and DL20](figures/recall_vs_budget.png)

### Deep Diagnostic & Failure-Recovery Figures

![Aspect-Drift Case Study Recovery](figures/aspect_drift_recovery.png)

![Per-Query Recall Delta for QCHE v2](figures/v2_per_query_delta.png)

![Latency vs Recall Pareto Frontier](figures/v1_vs_v2_pareto.png)

![Budget Signal Comparison: Entropy vs Rank-Disagreement](figures/budget_signal_comparison.png)

![DL19 Query Feature & Gain Correlation Heatmap](figures/query_feature_correlations.png)

### Honest Takeaways
- **What wins**: Fixed-budget RRF Hybrid Selection (**`G2_RRF_Full_v2`**) improves `R(rel=2)@100` by **+4.45 pts on DL19** and **+3.94 pts on held-out DL20** at matched MonoT5 scoring cost and near-identical latency (`1805.6` vs `1781.0 ms/q`).
- **What our ablations showed**: Standalone warm-up entropy budgeting (v1 `E_QuAM_AdaptBudget`) hurt DL20 (`0.6589 → 0.6436`). Rank-Disagreement (`H_RRF_Disagree_v2`) fixed that regression (`0.6660`), yet fixed-budget RRF remains the strongest overall policy.

---

## 4. Team & Work Distribution

| Partner | GitHub | Core Project Ownership | Presentation & Viva Ownership |
|---|---|---|---|
| **Het Monpara** *(Project Lead)* | [@Het2518](https://github.com/Het2518) | • Paper selection & scope alignment (`scope_confirmation.txt`, `paper_notes.md`)<br>• Experimental fairness protocol (DL19-only tuning, matched compute, held-out DL20 freeze)<br>• Statistical significance evaluation (`ttest_rel`, Wilcoxon) & result validation (`reproduction_notes.md`)<br>• Repository management, visualization design, and final presentation deck (`final_results.pptx`) | • **Slides 1–2**: Problem, recall ceiling & Quam (`Laff` + `SetAff`) architecture<br>• **Slides 7–8**: Experimental protocol, fairness controls & main v1/v2 results tables<br>• **Slide 10**: Conclusions, honest limitations & future directions<br>• **Q&A Focus**: Method novelty framing, test-leakage controls, statistical significance |
| **Kunj Shah** *(Implementation & Analysis Partner)* | [@Kunjshah06](https://github.com/Kunjshah06) | • Environment setup, CUDA verification & Windows compatibility layer (`win_compat.py`, `setup_and_smoke_test.py`)<br>• Code tracing (`code_map.md`) & official baseline execution across DL19/DL20 `c=50/100/1000` (`run_baseline.py`)<br>• Query-level error analysis & case studies (`analyze_failures.py`, `failure_cases.md`)<br>• QCHE v1 & v2 engineering (`qche.py`, `run_qche.py`, `run_qche_v2.py`, unit tests) | • **Slides 3–4**: Reproduction setup (Terrier BM25, MonoT5 on RTX 3050, graph artifacts) & baseline curves<br>• **Slides 5–6**: DL19 failure case studies (aspect drift vs. weak seeds) & QCHE design (`RRF`, FP16 prefiltering, Rank-Disagreement)<br>• **Slide 9**: Latency vs. effectiveness & component ablation diagnostics<br>• **Q&A Focus**: Frontier algorithm internals, FP16/prefilter engineering, failure cases |

---

## 5. Project Structure

```
ir_project/
├── README.md
├── scope_confirmation.txt             # Paper verification (needs instructor/lead sign-off)
├── paper_notes.md                     # Quam WSDM 2025 method summary & notation
├── code_map.md                        # File-by-file trace of Mandeep-Rathee/quam
├── environment/
│   ├── environment_freeze.txt         # Full pip freeze (.venv Python 3.10 + torch 2.6.0+cu124)
│   ├── setup_log.txt                  # Dependency & GPU verification log
│   └── git_commit.txt                 # Upstream Quam commit hash (56364b0)
├── configs/
│   ├── quam_dl19_budget50.yaml
│   ├── quam_dl19_budget100.yaml
│   ├── qche_validation.yaml
│   ├── qche_frozen_c50.json           # Frozen DL19 config (v1, c=50)
│   ├── qche_frozen_c100.json          # Frozen DL19 config (v1, c=100)
│   └── qche_v2_frozen_c100.json       # Frozen DL19 config (v2 RRF + Disagreement, c=100)
├── src/
│   ├── original_quam/                 # Unmodified upstream Quam/GAR source files
│   ├── qche/
│   │   ├── __init__.py
│   │   └── qche.py                    # QCHE v1 & v2 (RRF, prefilter, FP16, adaptive budget)
│   ├── win_compat.py                  # E:\ir_cache routing & ir_datasets Windows fix
│   ├── setup_and_smoke_test.py
│   ├── smoke_test_gpu.py
│   ├── test_qche_unit.py              # Unit tests for entropy, RRF, prefilter, rank-disagreement
│   ├── run_baseline.py                # Baseline runner (DL19 & DL20, c=50/100/1000)
│   ├── analyze_failures.py            # Per-query error analysis on DL19
│   ├── run_qche.py                    # QCHE v1 tuning (DL19) & uncached ablations
│   ├── run_qche_v2.py                 # QCHE v2 tuning (DL19) & v1 vs v2 evaluation
│   ├── generate_plots_and_tables.py   # Aggregates CSVs and renders figures/*.png
│   └── build_presentation.py          # Generates presentation/final_results.pptx
├── results/
│   ├── baseline_results.csv
│   ├── final_metrics.csv
│   ├── latency.csv
│   ├── raw_baseline/                  # Logs, TREC .res.gz runs, per-query metrics
│   └── raw_qche/                      # Tuning grids, ablation runs, significance tests
├── analysis/
│   ├── reproduction_notes.md
│   ├── failure_cases.md
│   └── query_analysis.csv
├── figures/                           # recall_vs_budget, ablation, latency, delta, entropy, v1_vs_v2
└── presentation/
    └── final_results.pptx
```

---

## 6. Exact Reproduction Commands (Windows / RTX 3050)

> **Platform note**: `pyterrier_pisa` does not publish Windows wheels, so [src/run_baseline.py](src/run_baseline.py) uses PyTerrier's `terrier_stemmed` BM25 index. Large caches (`msmarco-passage`, graphs, HF models) are routed to `E:\ir_cache` via [src/win_compat.py](src/win_compat.py).

```powershell
# Run from the cloned upstream `quam/` directory with its Python 3.10 CUDA `.venv`

# 1. Environment & GPU smoke test
.venv\Scripts\python.exe ..\ir_project\src\setup_and_smoke_test.py
.venv\Scripts\python.exe ..\ir_project\src\smoke_test_gpu.py
.venv\Scripts\python.exe ..\ir_project\src\test_qche_unit.py

# 2. Reproduce official Quam/GAR baselines (DL19 & DL20)
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 50   --s 10  --verbose --dl_type 19
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 100  --s 30  --verbose --dl_type 19
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 1000 --s 300 --verbose --dl_type 19
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 50   --s 10  --verbose --dl_type 20
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 100  --s 30  --verbose --dl_type 20
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 1000 --s 300 --verbose --dl_type 20

# 3. Failure analysis (DL19 only)
.venv\Scripts\python.exe ..\ir_project\src\analyze_failures.py

# 4. QCHE v1 tuning (DL19) & uncached evaluation (DL19 + frozen DL20)
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode tune_dl19 --budget 50  --s 10
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode tune_dl19 --budget 100 --s 30
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode eval --dl_type 19 --config_json ..\ir_project\configs\qche_frozen_c50.json
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode eval --dl_type 20 --config_json ..\ir_project\configs\qche_frozen_c50.json
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode eval --dl_type 19 --config_json ..\ir_project\configs\qche_frozen_c100.json
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode eval --dl_type 20 --config_json ..\ir_project\configs\qche_frozen_c100.json

# 5. QCHE v2 (RRF + FP16 + Top-64 Prefilter + Rank-Disagreement)
.venv\Scripts\python.exe ..\ir_project\src\run_qche_v2.py --mode tune_dl19 --budget 100 --s 30
.venv\Scripts\python.exe ..\ir_project\src\run_qche_v2.py --mode eval --dl_type 19 --v1_config ..\ir_project\configs\qche_frozen_c100.json --v2_config ..\ir_project\configs\qche_v2_frozen_c100.json
.venv\Scripts\python.exe ..\ir_project\src\run_qche_v2.py --mode eval --dl_type 20 --v1_config ..\ir_project\configs\qche_frozen_c100.json --v2_config ..\ir_project\configs\qche_v2_frozen_c100.json

# 6. Regenerate tables, plots, and slides
.venv\Scripts\python.exe ..\ir_project\src\generate_plots_and_tables.py
.venv\Scripts\python.exe ..\ir_project\src\build_presentation.py
```

---

## 7. Citation

```bibtex
@inproceedings{rathee2025quam,
  title     = {Quam: Adaptive Retrieval through Query Affinity Modelling},
  author    = {Rathee, Mandeep and MacAvaney, Sean and Anand, Avishek},
  booktitle = {Proceedings of the 18th ACM International Conference on Web Search and Data Mining (WSDM 2025)},
  pages     = {954--962},
  year      = {2025},
  doi       = {10.1145/3701551.3703584}
}
```
