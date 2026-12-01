# Adaptive Information Retrieval with Query-Aware Document Expansion

## IR Course Project — Reproduction and Extension of Quam (WSDM 2025)

---

### Project Overview

This project reproduces and extends **Quam: Adaptive Retrieval through Query Affinity Modelling** (Rathee, MacAvaney, and Anand, WSDM 2025). Quam improves retrieve-then-rerank systems by using a learned document-affinity graph to adaptively discover relevant passages that the initial retriever missed.

### Source Paper

| Field | Value |
|-------|-------|
| Title | Quam: Adaptive Retrieval through Query Affinity Modelling |
| Authors | Mandeep Rathee, Sean MacAvaney, Avishek Anand |
| Venue | WSDM 2025 |
| DOI | [10.1145/3701551.3703584](https://doi.org/10.1145/3701551.3703584) |
| Repository | [Mandeep-Rathee/quam](https://github.com/Mandeep-Rathee/quam) |
| Commit | `56364b0ca74abaf8cbf178bc24b797413102814f` |

### Proposed Extension

**QCHE** (Query-Confidence-Guided Hybrid Expansion):
1. **Hybrid candidate scoring**: Combine SetAff with direct BM25 and dense cosine signals for frontier candidate ranking.
2. **Confidence-aware budget allocation**: Use score entropy after the warm-up batch to assign per-query reranking budgets — uncertain queries get more exploration.

### Project Structure

```
ir_project/
├── README.md                     ← This file
├── scope_confirmation.txt        ← Paper / scope verification
├── paper_notes.md                ← Detailed paper summary
├── code_map.md                   ← Repository file-by-file analysis
├── environment/
│   ├── environment_freeze.txt    ← pip freeze output (after setup)
│   ├── setup_log.txt             ← Installation log (after setup)
│   └── git_commit.txt            ← Cloned repo commit hash
├── configs/
│   ├── quam_dl19_budget50.yaml   ← Baseline config
│   ├── quam_dl19_budget100.yaml  ← Baseline config
│   └── qche_validation.yaml      ← Extension config (after prototyping)
├── results/
│   ├── raw_baseline/             ← Untouched baseline run outputs
│   ├── raw_qche/                 ← Extension run outputs
│   ├── baseline_results.csv      ← Aggregated baseline metrics
│   ├── final_metrics.csv         ← Final comparison table
│   └── latency.csv               ← Runtime measurements
├── analysis/
│   ├── query_analysis.csv        ← Per-query metrics
│   ├── failure_cases.md          ← Case studies
│   └── notebooks/                ← Jupyter analysis notebooks
├── src/
│   ├── original_quam/            ← Unmodified code (reference copy)
│   └── qche/                     ← Proposed extension implementation
├── figures/
│   ├── recall_vs_budget.png
│   ├── per_query_delta.png
│   ├── latency_vs_effectiveness.png
│   └── ablation.png
└── presentation/
    └── final_results.pptx
```

### Exact Reproduction Commands (Windows / RTX 3050 GPU)

All commands assume the isolated Python 3.10 CUDA environment at `../quam/.venv` and run from `quam/`:

```powershell
# 1. Verify environment & GPU
.venv\Scripts\python.exe ..\ir_project\src\setup_and_smoke_test.py
.venv\Scripts\python.exe ..\ir_project\src\smoke_test_gpu.py

# 2. Reproduce official Quam/GAR baselines (unmodified QUAM & GAR, Terrier BM25)
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 50   --s 10  --verbose --dl_type 19
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 100  --s 30  --verbose --dl_type 19
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 1000 --s 300 --verbose --dl_type 19
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 50   --s 10  --verbose --dl_type 20
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 100  --s 30  --verbose --dl_type 20
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 1000 --s 300 --verbose --dl_type 20

# 3. DL19 query-level failure analysis & QCHE unit tests
.venv\Scripts\python.exe ..\ir_project\src\analyze_failures.py
.venv\Scripts\python.exe ..\ir_project\src\test_qche_unit.py

# 4. Tune QCHE on DL19 ONLY (freezes configs/qche_frozen_c*.json)
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode tune_dl19 --budget 50  --s 10
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode tune_dl19 --budget 100 --s 30

# 5. Uncached GPU ablations on DL19 & frozen evaluation on held-out DL20
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode eval --dl_type 19 --config_json ..\ir_project\configs\qche_frozen_c50.json
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode eval --dl_type 20 --config_json ..\ir_project\configs\qche_frozen_c50.json
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode eval --dl_type 19 --config_json ..\ir_project\configs\qche_frozen_c100.json
.venv\Scripts\python.exe ..\ir_project\src\run_qche.py --mode eval --dl_type 20 --config_json ..\ir_project\configs\qche_frozen_c100.json

# 6. QCHE v2 (RRF + Top-K Prefilter + FP16 + Rank-Disagreement Budget)
.venv\Scripts\python.exe ..\ir_project\src\run_qche_v2.py --mode tune_dl19 --budget 100 --s 30
.venv\Scripts\python.exe ..\ir_project\src\run_qche_v2.py --mode eval --dl_type 19 --v1_config ..\ir_project\configs\qche_frozen_c100.json --v2_config ..\ir_project\configs\qche_v2_frozen_c100.json
.venv\Scripts\python.exe ..\ir_project\src\run_qche_v2.py --mode eval --dl_type 20 --v1_config ..\ir_project\configs\qche_frozen_c100.json --v2_config ..\ir_project\configs\qche_v2_frozen_c100.json

# 7. Aggregate tables, plots, and presentation
.venv\Scripts\python.exe ..\ir_project\src\generate_plots_and_tables.py
.venv\Scripts\python.exe ..\ir_project\src\build_presentation.py
```

### Summary of Verified Results (`c = 100`, Uncached RTX 3050)

| Dataset | Method | Avg Docs Scored | nDCG@10 | nDCG@100 | R(rel=2)@100 | Latency (ms/q) |
|---|---|---|---|---|---|---|
| DL19 | BM25→MonoT5 | 97.79 | 0.6990 | 0.5633 | 0.4884 | 1296.2 |
| DL19 | QuAM + Laff (`A`) | 100.00 | 0.7277 | 0.6396 | 0.5935 | 1488.5 |
| DL19 | QCHE v1 Hybrid Fixed (`D`) | 100.00 | 0.7210 | 0.6556 | 0.6226 | 2196.1 |
| DL19 | QCHE v2 RRF + Top-64 (`G`) | 100.00 | **0.7288** | 0.6669 | 0.6312 | 1652.1 |
| DL19 | **QCHE v2 RRF Full (`G2`)** | 100.00 | 0.7268 | **0.6703** | **0.6380** | 1982.5 |
| DL20 | BM25→MonoT5 | 96.83 | 0.6701 | 0.5636 | 0.5653 | 1321.4 |
| DL20 | QuAM + Laff (`A`) | 98.15 | 0.7027 | 0.6358 | 0.6589 | 1781.0 |
| DL20 | QCHE v1 Hybrid Fixed (`D`) | 98.15 | **0.7090** | 0.6438 | 0.6754 | 2005.7 |
| DL20 | QCHE v2 RRF + Top-64 (`G`) | 98.15 | 0.7016 | 0.6422 | 0.6670 | **1615.5** |
| DL20 | **QCHE v2 RRF Full (`G2`)** | 98.15 | 0.7070 | **0.6529** | **0.6982** | 1805.6 |

Full tables: `results/baseline_results.csv`, `results/final_metrics.csv`, `results/latency.csv`.

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| nDCG@10 | Ranking quality of top 10 results |
| nDCG@c | Ranking quality over entire budget |
| R(rel=2)@c | Recall of highly-relevant passages within budget |

### Key Rules

1. **Tune on DL19 only.** Freeze all configuration before running DL20.
2. **Never modify the original Quam code.** Create a separate `qche/` module.
3. **Match compute budgets.** Report actual documents scored, not just budget parameter.
4. **Save everything.** Commands, configs, logs, raw outputs, environment freeze.
5. **Report honestly.** If the extension doesn't improve, explain why through ablations.

### Team

| Role | Member | Responsibility |
|------|--------|---------------|
| Project Lead / Repo Owner | [Het Monpara (@Het2518)](https://github.com/Het2518) | Confirm scope, review results, prepare presentation |
| Partner / Collaborator | [Kunj Shah (@Kunjshah06)](https://github.com/Kunjshah06) | Repo setup, baselines, code tracing, prototype, ablations |

### Status

- [ ] Scope confirmation (project-lead sign-off on `scope_confirmation.txt`)
- [x] Paper summary written (`paper_notes.md`)
- [x] Code map completed (`code_map.md`)
- [x] Repository cloned (`../quam`, commit `56364b0`)
- [x] Environment set up and GPU smoke-tested (`environment/environment_freeze.txt`, `setup_log.txt`)
- [x] Baseline DL19 reproduction (`c=50, 100, 1000`)
- [x] Baseline DL20 reproduction (`c=50, 100, 1000`)
- [x] Query-level failure analysis (`analysis/query_analysis.csv`, `analysis/failure_cases.md`)
- [x] QCHE prototype & unit tests (`src/qche/qche.py`, `src/test_qche_unit.py`)
- [x] DL19 tuning & ablation experiments (`c=50, 100`)
- [x] Held-out DL20 evaluation (`c=50, 100`, frozen configs)
- [x] Figures, summary tables & presentation deck (`figures/*.png`, `presentation/final_results.pptx`)
