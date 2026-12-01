# Reproduction Notes

---

## Reproduction Environment

| Field | Value |
|-------|-------|
| Python version | `3.10.21` (isolated `.venv` via `uv`) |
| PyTorch version | `2.6.0+cu124` |
| CUDA available | `True` |
| GPU model | `NVIDIA GeForce RTX 3050 A Laptop GPU` (4094 MB VRAM) |
| OS | Windows 11 (native) |
| Quam commit | `56364b0ca74abaf8cbf178bc24b797413102814f` |
| Date reproduced | `2026-12-01` |

### Platform Adaptations (Documented)
1. **`pyterrier_pisa` unavailable on Windows**: PyPI only provides `manylinux` Linux wheels for `pyterrier_pisa`. In `ir_project/src/run_baseline.py`, the first-stage BM25 retriever uses `pt.terrier.Retriever.from_dataset("msmarco_passage", "terrier_stemmed", wmodel="BM25") % 1000` instead of `PisaIndex.from_dataset("msmarco_passage").bm25()`.
2. **`QUAM` and `GAR` untouched**: Both `pyterrier_quam.py` and `gar_aff.py` are imported unmodified from `../quam/`.
3. **Windows `ir_datasets` fix**: `ir_project/src/win_compat.py` closes `NamedTemporaryFile` handles before `os.replace` and redirects large caches to `E:\ir_cache`.

---

## Commands Executed (DL19)

```powershell
# DL19 Budget 50 (s=10)
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 50 --s 10 --verbose --dl_type 19

# DL19 Budget 100 (s=30)
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 100 --s 30 --verbose --dl_type 19

# DL19 Budget 1000 (s=300)
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 1000 --s 300 --verbose --dl_type 19
```

---

## Results Comparison: Our Fresh Reproduction vs. Authors' Saved Runs (`saved_pyterrier_runs/gbm25/`)

> Note: "Authors (Saved)" values are directly evaluated from the authors' released `.res.gz` runs in `quam/saved_pyterrier_runs/gbm25/` using `ir_measures`.

### DL19, Budget 50 (`s = 10`)

| Method | Metric | Authors (Saved) | Ours (Fresh GPU) | Delta | Avg Docs Scored | Latency (ms/q) |
|--------|--------|-----------------|------------------|-------|-----------------|----------------|
| BM25→MonoT5 | nDCG@10 | 0.6763 | 0.6813 | +0.0050 | 48.95 | 847.2 |
| BM25→MonoT5 | nDCG@50 | 0.5461 | 0.5414 | -0.0047 | 48.95 | 847.2 |
| BM25→MonoT5 | R(rel=2)@50 | 0.3893 | 0.3893 | 0.0000 | 48.95 | 847.2 |
| GAR (Gc) | nDCG@10 | 0.6942 | 0.6882 | -0.0060 | 50.00 | 1356.4 |
| GAR (Gc) | nDCG@50 | 0.5730 | 0.5648 | -0.0082 | 50.00 | 1356.4 |
| GAR (Gc) | R(rel=2)@50 | 0.4265 | 0.4173 | -0.0092 | 50.00 | 1356.4 |
| Quam (Gc) | nDCG@10 | 0.7070 | 0.6948 | -0.0122 | 50.00 | 1418.5 |
| Quam (Gc) | nDCG@50 | 0.5883 | 0.5775 | -0.0108 | 50.00 | 1418.5 |
| Quam (Gc) | R(rel=2)@50 | 0.4488 | 0.4392 | -0.0096 | 50.00 | 1418.5 |
| GAR (Laff Gₐ) | nDCG@10 | 0.7132 | 0.7042 | -0.0090 | 50.00 | 1496.1 |
| GAR (Laff Gₐ) | nDCG@50 | 0.6055 | 0.5962 | -0.0093 | 50.00 | 1496.1 |
| GAR (Laff Gₐ) | R(rel=2)@50 | 0.4507 | 0.4447 | -0.0060 | 50.00 | 1496.1 |
| Quam + Laff (Gₐ) | nDCG@10 | 0.7062 | 0.6986 | -0.0076 | 50.00 | 1417.6 |
| Quam + Laff (Gₐ) | nDCG@50 | 0.6150 | 0.5981 | -0.0169 | 50.00 | 1417.6 |
| Quam + Laff (Gₐ) | R(rel=2)@50 | 0.4802 | **0.4605** | -0.0197 | 50.00 | 1417.6 |

### DL19, Budget 100 (`s = 30`)

| Method | Metric | Authors (Saved) | Ours (Fresh GPU) | Delta | Avg Docs Scored | Latency (ms/q) |
|--------|--------|-----------------|------------------|-------|-----------------|----------------|
| BM25→MonoT5 | nDCG@10 | 0.6938 | 0.6990 | +0.0052 | 97.79 | 1426.7 |
| BM25→MonoT5 | nDCG@100 | 0.5707 | 0.5633 | -0.0074 | 97.79 | 1426.7 |
| BM25→MonoT5 | R(rel=2)@100 | 0.4971 | 0.4884 | -0.0087 | 97.79 | 1426.7 |
| GAR (Gc) | nDCG@10 | 0.7164 | 0.7170 | +0.0006 | 100.00 | 1847.1 |
| GAR (Gc) | nDCG@100 | 0.6052 | 0.5954 | -0.0098 | 100.00 | 1847.1 |
| GAR (Gc) | R(rel=2)@100 | 0.5467 | 0.5393 | -0.0074 | 100.00 | 1847.1 |
| Quam (Gc) | nDCG@10 | 0.7116 | 0.7125 | +0.0009 | 100.00 | 1807.5 |
| Quam (Gc) | nDCG@100 | 0.6148 | 0.6023 | -0.0125 | 100.00 | 1807.5 |
| Quam (Gc) | R(rel=2)@100 | 0.5644 | 0.5504 | -0.0140 | 100.00 | 1807.5 |
| GAR (Laff Gₐ) | nDCG@10 | 0.7277 | **0.7325** | +0.0048 | 100.00 | 1565.0 |
| GAR (Laff Gₐ) | nDCG@100 | 0.6477 | **0.6435** | -0.0042 | 100.00 | 1565.0 |
| GAR (Laff Gₐ) | R(rel=2)@100 | 0.5995 | 0.5930 | -0.0065 | 100.00 | 1565.0 |
| Quam + Laff (Gₐ) | nDCG@10 | 0.7202 | 0.7277 | +0.0075 | 100.00 | 1545.0 |
| Quam + Laff (Gₐ) | nDCG@100 | 0.6515 | 0.6396 | -0.0119 | 100.00 | 1545.0 |
| Quam + Laff (Gₐ) | R(rel=2)@100 | 0.6114 | **0.5935** | -0.0179 | 100.00 | 1545.0 |

### DL19, Budget 1000 (`s = 300`)

| Method | Metric | Authors (Saved) | Ours (Fresh GPU) | Delta | Avg Docs Scored | Latency (ms/q) |
|--------|--------|-----------------|------------------|-------|-----------------|----------------|
| BM25→MonoT5 | nDCG@10 | 0.7251 | 0.7199 | -0.0052 | 976.86 | 14958.1 |
| BM25→MonoT5 | nDCG@1000 | 0.6964 | 0.6981 | +0.0017 | 976.86 | 14958.1 |
| BM25→MonoT5 | R(rel=2)@1000 | 0.7555 | 0.7553 | -0.0002 | 976.86 | 14958.1 |
| GAR (Gc) | nDCG@10 | 0.7187 | 0.7161 | -0.0026 | 1000.00 | 17847.3 |
| GAR (Gc) | nDCG@1000 | 0.7361 | 0.7412 | +0.0051 | 1000.00 | 17847.3 |
| GAR (Gc) | R(rel=2)@1000 | 0.8331 | 0.8363 | +0.0032 | 1000.00 | 17847.3 |
| Quam (Gc) | nDCG@10 | 0.7222 | 0.7307 | +0.0085 | 1000.00 | 16476.6 |
| Quam (Gc) | nDCG@1000 | 0.7417 | 0.7511 | +0.0094 | 1000.00 | 16476.6 |
| Quam (Gc) | R(rel=2)@1000 | 0.8304 | 0.8369 | +0.0065 | 1000.00 | 16476.6 |
| GAR (Laff Gₐ) | nDCG@10 | 0.7158 | 0.7339 | +0.0181 | 1000.00 | 20219.8 |
| GAR (Laff Gₐ) | nDCG@1000 | 0.7468 | 0.7612 | +0.0144 | 1000.00 | 20219.8 |
| GAR (Laff Gₐ) | R(rel=2)@1000 | 0.8612 | 0.8699 | +0.0087 | 1000.00 | 20219.8 |
| Quam + Laff (Gₐ) | nDCG@10 | 0.7310 | **0.7411** | +0.0101 | 1000.00 | 33349.9 |
| Quam + Laff (Gₐ) | nDCG@1000 | 0.7582 | **0.7705** | +0.0123 | 1000.00 | 33349.9 |
| Quam + Laff (Gₐ) | R(rel=2)@1000 | 0.8668 | **0.8738** | +0.0070 | 1000.00 | 33349.9 |

---

## Explaining the Differences

1. **First-stage BM25 engine (Terrier vs. PISA)**:
   - `PisaIndex.from_dataset('msmarco_passage').bm25()` (used in `quam/run.py`) uses PISA's Porter2 stemmer and default BM25 parameters (`k1=0.9, b=0.4`), whereas `pt.terrier.Retriever.from_dataset('msmarco_passage', 'terrier_stemmed', wmodel='BM25')` uses Terrier's Porter stemmer and Terrier BM25 defaults (`k1=1.2, b=0.75`).
   - Additionally, for 1 of the 43 DL19 queries, Terrier BM25 returned only 5 initial passages (so static `bm25_monot5` scored `48.95`, `97.79`, and `976.86` docs/query on average instead of `50`, `100`, `1000`), while `GAR` and `QuAM` expanded via the corpus/Laff graph to reach the full `50.0`, `100.0`, `1000.0` budget.
2. **Overall consistency**:
   - Every qualitative trend reported in the WSDM 2025 paper reproduces cleanly:
     - Adaptive graph expansion (`GAR`/`QuAM`) consistently beats static `BM25→MonoT5` on `Recall@c` across all budgets (`+7.1` pts at `c=50`, `+10.5` pts at `c=100`, `+11.8` pts at `c=1000`).
     - `QuAM` (SetAff) outperforms `GAR` on `Gc` across all budgets.
     - `Laff` (`Gₐ`) substantially boosts both `GAR` and `QuAM` over `Gc`.
     - `QuAM_Laff` achieves the highest `R(rel=2)@c` at every budget (`0.4605`, `0.5935`, `0.8738`).

---

## DL20 Validation

### Commands Executed (DL20)

```powershell
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 50 --s 10 --verbose --dl_type 20
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 100 --s 30 --verbose --dl_type 20
.venv\Scripts\python.exe ..\ir_project\src\run_baseline.py --budget 1000 --s 300 --verbose --dl_type 20
```

> **Note on query `1105792` in DL20**: Terrier's MatchOp parser returned an empty result set for 1 of 54 queries (`1105792`, containing `define:` which Terrier parses as a field specifier `DEFINE`). Thus 53/54 queries produced results (`avg_docs_scored = 49.07`, `98.15`, `981.48` for adaptive methods). Keeping this unaltered preserves consistency across all DL20 runs.

### DL20, Budget 50 (`s = 10`)

| Method | Metric | Authors (Saved) | Ours (Fresh GPU) | Delta | Avg Docs Scored | Latency (ms/q) |
|--------|--------|-----------------|------------------|-------|-----------------|----------------|
| BM25→MonoT5 | nDCG@10 | 0.6609 | 0.6605 | -0.0004 | 48.69 | 2224.7 |
| BM25→MonoT5 | nDCG@50 | 0.5487 | 0.5423 | -0.0064 | 48.69 | 2224.7 |
| BM25→MonoT5 | R(rel=2)@50 | 0.4651 | 0.4598 | -0.0053 | 48.69 | 2224.7 |
| GAR (Gc) | nDCG@10 | 0.6794 | 0.6786 | -0.0008 | 49.07 | 2613.7 |
| GAR (Gc) | nDCG@50 | 0.5689 | 0.5600 | -0.0089 | 49.07 | 2613.7 |
| GAR (Gc) | R(rel=2)@50 | 0.5011 | 0.4775 | -0.0236 | 49.07 | 2613.7 |
| Quam (Gc) | nDCG@10 | 0.6771 | 0.6801 | +0.0030 | 49.07 | 3245.9 |
| Quam (Gc) | nDCG@50 | 0.5735 | 0.5687 | -0.0048 | 49.07 | 3245.9 |
| Quam (Gc) | R(rel=2)@50 | 0.5063 | 0.4982 | -0.0081 | 49.07 | 3245.9 |
| GAR (Laff Gₐ) | nDCG@10 | 0.6977 | 0.6926 | -0.0051 | 49.07 | 2934.2 |
| GAR (Laff Gₐ) | nDCG@50 | 0.6022 | 0.5897 | -0.0125 | 49.07 | 2934.2 |
| GAR (Laff Gₐ) | R(rel=2)@50 | 0.5494 | 0.5299 | -0.0195 | 49.07 | 2934.2 |
| Quam + Laff (Gₐ) | nDCG@10 | 0.7158 | **0.7009** | -0.0149 | 49.07 | 3598.9 |
| Quam + Laff (Gₐ) | nDCG@50 | 0.6166 | **0.5992** | -0.0174 | 49.07 | 3598.9 |
| Quam + Laff (Gₐ) | R(rel=2)@50 | 0.5583 | **0.5373** | -0.0210 | 49.07 | 3598.9 |

### DL20, Budget 100 (`s = 30`)

| Method | Metric | Authors (Saved) | Ours (Fresh GPU) | Delta | Avg Docs Scored | Latency (ms/q) |
|--------|--------|-----------------|------------------|-------|-----------------|----------------|
| BM25→MonoT5 | nDCG@10 | 0.6754 | 0.6701 | -0.0053 | 96.83 | 5271.5 |
| BM25→MonoT5 | nDCG@100 | 0.5742 | 0.5636 | -0.0106 | 96.83 | 5271.5 |
| BM25→MonoT5 | R(rel=2)@100 | 0.5685 | 0.5653 | -0.0032 | 96.83 | 5271.5 |
| GAR (Gc) | nDCG@10 | 0.7025 | 0.6913 | -0.0112 | 98.15 | 4737.7 |
| GAR (Gc) | nDCG@100 | 0.6029 | 0.5913 | -0.0116 | 98.15 | 4737.7 |
| GAR (Gc) | R(rel=2)@100 | 0.6066 | 0.5965 | -0.0101 | 98.15 | 4737.7 |
| Quam (Gc) | nDCG@10 | 0.6977 | 0.6918 | -0.0059 | 98.15 | 1503.6 |
| Quam (Gc) | nDCG@100 | 0.6082 | 0.6027 | -0.0055 | 98.15 | 1503.6 |
| Quam (Gc) | R(rel=2)@100 | 0.6061 | 0.6032 | -0.0029 | 98.15 | 1503.6 |
| GAR (Laff Gₐ) | nDCG@10 | 0.7165 | 0.7013 | -0.0152 | 98.15 | 1346.8 |
| GAR (Laff Gₐ) | nDCG@100 | 0.6418 | 0.6248 | -0.0170 | 98.15 | 1346.8 |
| GAR (Laff Gₐ) | R(rel=2)@100 | 0.6652 | 0.6458 | -0.0194 | 98.15 | 1346.8 |
| Quam + Laff (Gₐ) | nDCG@10 | 0.7145 | **0.7027** | -0.0118 | 98.15 | 1349.4 |
| Quam + Laff (Gₐ) | nDCG@100 | 0.6454 | **0.6358** | -0.0096 | 98.15 | 1349.4 |
| Quam + Laff (Gₐ) | R(rel=2)@100 | 0.6639 | **0.6589** | -0.0050 | 98.15 | 1349.4 |

### DL20, Budget 1000 (`s = 300`)

| Method | Metric | Authors (Saved) | Ours (Fresh GPU) | Delta | Avg Docs Scored | Latency (ms/q) |
|--------|--------|-----------------|------------------|-------|-----------------|----------------|
| BM25→MonoT5 | nDCG@10 | 0.7162 | 0.7057 | -0.0105 | 936.57 | 15131.3 |
| BM25→MonoT5 | nDCG@1000 | 0.7096 | 0.6942 | -0.0154 | 936.57 | 15131.3 |
| BM25→MonoT5 | R(rel=2)@1000 | 0.8048 | 0.7887 | -0.0161 | 936.57 | 15131.3 |
| GAR (Gc) | nDCG@10 | 0.7107 | 0.6999 | -0.0108 | 981.48 | 18872.7 |
| GAR (Gc) | nDCG@1000 | 0.7481 | 0.7353 | -0.0128 | 981.48 | 18872.7 |
| GAR (Gc) | R(rel=2)@1000 | 0.8822 | 0.8652 | -0.0170 | 981.48 | 18872.7 |
| Quam (Gc) | nDCG@10 | 0.7073 | 0.6951 | -0.0122 | 981.48 | 18108.3 |
| Quam (Gc) | nDCG@1000 | 0.7475 | 0.7340 | -0.0135 | 981.48 | 18108.3 |
| Quam (Gc) | R(rel=2)@1000 | 0.8831 | 0.8662 | -0.0169 | 981.48 | 18108.3 |
| GAR (Laff Gₐ) | nDCG@10 | 0.7062 | 0.6920 | -0.0142 | 981.48 | 16175.0 |
| GAR (Laff Gₐ) | nDCG@1000 | 0.7512 | 0.7377 | -0.0135 | 981.48 | 16175.0 |
| GAR (Laff Gₐ) | R(rel=2)@1000 | 0.8952 | 0.8790 | -0.0162 | 981.48 | 16175.0 |
| Quam + Laff (Gₐ) | nDCG@10 | 0.7067 | 0.6942 | -0.0125 | 981.48 | 14445.8 |
| Quam + Laff (Gₐ) | nDCG@1000 | 0.7549 | **0.7395** | -0.0154 | 981.48 | 14445.8 |
| Quam + Laff (Gₐ) | R(rel=2)@1000 | 0.9005 | **0.8824** | -0.0181 | 981.48 | 14445.8 |
