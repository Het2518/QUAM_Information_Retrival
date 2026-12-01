# Failure Cases and Query-Level Analysis (TREC DL19)

**Analysis Scope**: TREC DL19 (43 validation queries) across `c=50 (s=10)`, `c=100 (s=30)`, and `c=1000 (s=300)`.
**Full per-query dataset**: [query_analysis.csv](file:///c:/Users/VASU%20MONPARA/OneDrive/Desktop/IR/ir_project/analysis/query_analysis.csv)

---

## Aggregate Per-Query Breakdown (QuAM_Laff vs. BM25→MonoT5)

| Budget `c` | Mean `Δ R(rel=2)@c` | Rescued `rel≥2` | Dropped `rel≥2` | Improved / Hurt / Tie |
|---|---|---|---|---|
| `50` (`s=10`) | **+0.0712** | 158 | 61 | 26 / 4 / 13 |
| `100` (`s=30`) | **+0.1051** | 317 | 121 | 30 / 5 / 8 |
| `1000` (`s=300`) | **+0.1185** | 419 | 38 | 26 / 2 / 15 |

### Key Empirical Observation for QCHE Component B (Entropy)
- With uncalibrated softmax temperature `T=1.0` on the top-16 MonoT5 log-probabilities, normalized entropy `u(q)` clusters tightly in `[0.76, 1.00]` for most queries because MonoT5 scores on top passages lie near `[-3.0, -0.005]`.
- Therefore, Component B **must** calibrate temperature `T` (e.g., `T ∈ {0.1, 0.25, 0.5}`) or use top-batch score variance on DL19 so `u(q)` meaningfully separates confident vs. uncertain queries.

---

## Representative Case Studies (`c = 100, s = 30`)

### Case 1 (Major Rescue): `"what is the most popular food in switzerland"` (`qid: 833860`)
- **Category**: Missed-relevant rescued by Laff graph expansion
- **Metrics**: `BM25→MonoT5` `R@100 = 0.333`, `nDCG@10 = 0.953` → `QuAM_Laff` `R@100 = 0.833`, `nDCG@10 = 0.977`
- **What happened**: `42` new graph candidates scored; **21** `rel≥2` passages were rescued with **0** dropped.
- **Why Quam succeeded**: Strong seed passages (e.g., `6230226`, `rel=3`, discussing Swiss cuisine/cheese/fondue) connected via high Laff edges to other Swiss food passages missed by BM25 vocabulary matching.

### Case 2 (Complete Recall Rescue): `"who is robert gray"` (`qid: 1037798`)
- **Category**: Missed-relevant rescued (`100%` recall reached)
- **Metrics**: `BM25→MonoT5` `R@100 = 0.571` → `QuAM_Laff` `R@100 = 1.000` (`nDCG@10 = 0.293` unchanged)
- **What happened**: `39` graph candidates scored; all **3** remaining `rel≥2` passages were rescued (`0` dropped).
- **Diagnosis**: Notice `nDCG@10` remained `0.293` because an ambiguous namesake (`8760866`, Robert Gray MS governor candidate, `rel=0`) ranked #1 under MonoT5 while relevant passages about Captain Robert Gray / the intended entity sat deeper in the list.

### Case 3 (High-Recall Lexical Variant Rescue): `"define visceral?"` (`qid: 1106007`)
- **Category**: Missed-relevant rescued
- **Metrics**: `BM25→MonoT5` `R@100 = 0.268`, `nDCG@10 = 0.796` → `QuAM_Laff` `R@100 = 0.585`, `nDCG@10 = 0.726`
- **What happened**: Rescued **13** `rel≥2` passages (`0` dropped) via dictionary/medical neighbour clusters (`2672608`, `rel=2`).

### Case 4 (Topic-Aspect Drift / Noisy Neighbour): `"what is physical description of spruce"` (`qid: 1113437`)
- **Category**: **Noisy-neighbour / Aspect-drift failure**
- **Metrics**: `BM25→MonoT5` `R@100 = 0.240`, `nDCG@10 = 0.398` → `QuAM_Laff` `R@100 = 0.120`, `nDCG@10 = 0.273`
- **What happened**: `39` graph candidates were scored; **0** `rel≥2` passages were rescued while **3** `rel≥2` passages from BM25 were displaced (`dropped=3`).
- **Root cause**: Top-ranked passages included general encyclopedia entries on the spruce genus (*Picea*, `5938418`, `rel=0`). Laff propagated to general forestry/spruce taxonomy neighbours rather than passages satisfying the specific query aspect (**physical description / needles / bark**, e.g. missed `1681785`).
- **How QCHE addresses this**: `SetAff` alone only measures document-to-document co-relevance with `S`. Adding direct query-to-candidate **BM25 + dense semantic similarity** (`Component A`) penalizes off-aspect neighbours that omit `"physical"` / `"description"` / morphological cues.

### Case 5 (Broad Topic Drift): `"what is the daily life of thai people"` (`qid: 1112341`)
- **Category**: **Noisy-neighbour / Aspect-drift failure** (persists even at `c=1000`: `0.571 → 0.479`)
- **Metrics**: `BM25→MonoT5` `R@100 = 0.151` → `QuAM_Laff` `R@100 = 0.101` (`rescued=0`, `dropped=6`)
- **Root cause**: With `119` relevant passages on Thailand/Thai culture, expanding from top seed passages pulled in off-topic Thailand facts instead of retaining BM25 candidates matching `"daily life"`.
- **How QCHE addresses this**: Query-anchored hybrid scoring (`λ₂·BM25(q,d) + λ₃·Cos(e(q), e(d))`) keeps expansion anchored to the specific aspect `"daily life"` rather than generic `"Thai"` hubs.

### Case 6 (Weak Seed / Lexical Trap): `"what are the three percenters?"` (`qid: 1121709`)
- **Category**: **Weak-seed failure** (`0.0` recall across ALL pipelines at `c=50` and `c=100`)
- **Metrics**: `BM25→MonoT5` `R@100 = 0.000`, `nDCG@10 = 0.000` | `QuAM_Laff` `R@100 = 0.000`, `nDCG@10 = 0.000`
- **Root cause**: BM25 matched generic `"percent"` passages (e.g., `3709755`: *"10 percent of what they READ. 20 percent..."*). Because every seed in `S` was about percentages rather than the political group (`3423067`), all `48` graph neighbours were trapped in the wrong lexical cluster.
- **Note**: Neither `QuAM` nor graph-frontier hybrid scoring alone can rescue a query whose initial BM25 top-1000 pool contains zero on-topic seeds (a fundamental limitation of local corpus-graph traversal).

### Case 7 (Sparse BM25 Pool): `"what is theraderm used for"` (`qid: 855410`)
- **Category**: Sparse first-stage retrieval (`bm25_pool = 5`)
- **Metrics**: `BM25→MonoT5` `R@100 = 1.000` | `QuAM_Laff` `R@100 = 1.000` (`new_graph_candidates = 95`)
- **Observation**: Terrier BM25 returned only `5` hits; Quam filled the remaining `95` budget slots from graph neighbours.

---

## Summary Diagnosis Motivating QCHE

| Failure Pattern | Observed Count (`c=100`) | Motivated QCHE Mechanism |
|---|---|---|
| Aspect drift into topically broad graph hubs (`1113437`, `1112341`, `47923`) | 5 hurt queries (`-121` total `rel≥2` displaced across DL19) | **Component A**: Hybrid frontier score combining `SetAff(d,S)` + `BM25(q,d)` + `Cos(e(q),e(d))` |
| Budget waste on settled/low-variance queries vs. high-need ambiguous queries | Variable per-query marginal gain across `c=50→100→1000` | **Component B**: Calibrated score-uncertainty budget allocation `c(q)` |
| Total seed failure (`1121709`) | 1 query | Fundamental limitation (documented honestly; first-stage dense retrieval needed) |
