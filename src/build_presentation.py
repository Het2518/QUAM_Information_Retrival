#!/usr/bin/env python3
"""
build_presentation.py
=====================
Generates the 10-slide presentation deck at presentation/final_results.pptx
matching Section 10 of the Handoff Guide, populated strictly from verified
project results and generated figures.
"""

import os
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
RES_DIR = os.path.join(PROJECT_ROOT, "results")
OUT_PPTX = os.path.join(PROJECT_ROOT, "presentation", "final_results.pptx")

NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x55, 0x55, 0x55)


def add_title_and_bullets(prs, title: str, bullets: list, subtitle: str = None):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    for p in slide.shapes.title.text_frame.paragraphs:
        p.font.size = Pt(26)
        p.font.bold = True
        p.font.color.rgb = NAVY

    tf = slide.placeholders[1].text_frame
    tf.clear()
    if subtitle:
        p = tf.paragraphs[0]
        p.text = subtitle
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = MUTED
        p.space_after = Pt(10)
        start_idx = 1
    else:
        start_idx = 0

    for idx, b in enumerate(bullets):
        p = tf.paragraphs[0] if (idx == 0 and start_idx == 0) else tf.add_paragraph()
        p.text = b
        p.level = 0
        p.font.size = Pt(15)
        p.font.color.rgb = DARK
        p.space_after = Pt(6)
    return slide


def add_figure_slide(prs, title: str, img_name: str, caption: str):
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # title only
    slide.shapes.title.text = title
    for p in slide.shapes.title.text_frame.paragraphs:
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = NAVY

    img_path = os.path.join(FIG_DIR, img_name)
    if os.path.exists(img_path):
        slide.shapes.add_picture(img_path, Inches(0.5), Inches(1.2), width=Inches(9.0))

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(6.6), Inches(9.0), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    p.text = caption
    p.font.size = Pt(12)
    p.font.color.rgb = MUTED
    return slide


def add_table_slide(prs, title: str, headers: list, rows: list, note: str = ""):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
    for p in slide.shapes.title.text_frame.paragraphs:
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = NAVY

    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(n_rows, n_cols, Inches(0.4), Inches(1.25), Inches(9.2), Inches(0.42 * n_rows))
    table = table_shape.table

    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = str(h)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(11)
            p.font.bold = True
            p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, r in enumerate(rows, start=1):
        for j, val in enumerate(r):
            cell = table.cell(i, j)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(10.5)
                p.font.color.rgb = DARK

    if note:
        tb = slide.shapes.add_textbox(Inches(0.4), Inches(6.55), Inches(9.2), Inches(0.55))
        p = tb.text_frame.paragraphs[0]
        p.text = note
        p.font.size = Pt(11)
        p.font.color.rgb = MUTED
    return slide


def main():
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    final_df = pd.read_csv(os.path.join(RES_DIR, "final_metrics.csv"))

    # Slide 1: Problem and motivation
    add_title_and_bullets(
        prs,
        "1. Problem & Motivation: The Retrieve-then-Rerank Recall Ceiling",
        [
            "Standard two-stage IR (BM25 → MonoT5) scores a fixed top-c pool.",
            "Any relevant passage missed by BM25 cannot be rescued by MonoT5.",
            "Adaptive retrieval explores corpus-graph neighbours of top-scored passages.",
            "Challenge: Indiscriminate graph expansion wastes reranking budget on noisy neighbours.",
            "Hardware & Scope: Fresh reproduction + controlled extension on RTX 3050 (4 GB VRAM).",
        ],
        subtitle="Adaptive IR with Query-Aware Graph Expansion — Quam (WSDM 2025) & QCHE",
    )

    # Slide 2: Selected paper and contributions
    add_title_and_bullets(
        prs,
        "2. Selected Paper: Quam (Rathee, MacAvaney & Anand, WSDM 2025)",
        [
            "Laff (Learned Document Affinity): BERT-base cross-encoder predicts document-pair co-relevance.",
            "Rescores corpus-graph edges Gc → affinity graph Gₐ (macavaney/...corpusgraph.bm25.128.laff).",
            "SetAff(d, S) = Σ_{d'∈S} P(Rel(d')|q) · f(d, d') prioritizes frontier neighbours.",
            "Alternates scoring batches from initial BM25 pool R₀ and SetAff frontier F until budget c.",
            "Scope note: Quam performs graph-based adaptive candidate selection, not generative text expansion.",
        ],
    )

    # Slide 3: Our reproduction setup
    add_title_and_bullets(
        prs,
        "3. Reproduction Setup & Platform Validation",
        [
            "Corpus: MS MARCO Passage (~8.84M passages); Validation: TREC DL19 (43q); Test: DL20 (54q).",
            "First-stage BM25: PyTerrier Terrier BM25 (Windows substitute for Linux-only pyterrier_pisa).",
            "Neural Reranker: castorini/monot5-base-msmarco (b=16) on NVIDIA RTX 3050 Laptop GPU.",
            "Graphs: Corpus graph Gc & Laff graph Gₐ limited to k=16 neighbours; paired budgets c=50/100/1000.",
            "Original QUAM (pyterrier_quam.py) & GAR (gar_aff.py) kept 100% unmodified for baselines.",
        ],
    )

    # Slide 4: Baseline reproduction
    add_figure_slide(
        prs,
        "4. Baseline Reproduction Across Budgets (DL19 & DL20)",
        "recall_vs_budget.png",
        "Fresh GPU runs confirm paper trends: QuAM_Laff lifts DL19 R@100 from 0.4884 → 0.5935 and DL20 R@100 from 0.5653 → 0.6589.",
    )

    # Slide 5: Failure analysis
    add_title_and_bullets(
        prs,
        "5. Query-Level Failure Analysis on DL19 (T6)",
        [
            "At c=100, QuAM_Laff improved 30/43 queries (317 rel≥2 rescued), but hurt 5 queries (121 dropped).",
            "Major Rescue (qid 833860 'most popular food in switzerland'): R@100 jumped 0.333 → 0.833 (+21 rescued).",
            "Aspect Drift (qid 1113437 'physical description of spruce'): R@100 dropped 0.240 → 0.120.",
            "  → Laff drifted to general spruce taxonomy hubs, missing morphological description cues.",
            "Weak Seed (qid 1121709 'three percenters'): 0.000 recall — BM25 seeded 'percent' noise.",
            "Observation: SetAff ignores direct query-candidate alignment once frontier expands.",
        ],
    )

    # Slide 6: Proposed extension QCHE
    add_title_and_bullets(
        prs,
        "6. Proposed Extension: QCHE (Query-Confidence-Guided Hybrid Expansion)",
        [
            "Component A — Hybrid Frontier Scoring (keeps query aspect anchored):",
            "  H(q,d,S) = λ₁·Norm(SetAff(d,S)) + λ₂·Norm(BM25(q,d)) + λ₃·Norm(Cos(e(q), e(d)))",
            "  Uses Terrier corpus-IDF BM25 + BAAI/bge-small-en-v1.5 embeddings (cached per docno).",
            "Component B — Confidence-Aware Budget Allocation:",
            "  After warm-up batch m=16, compute normalized MonoT5 entropy u(q) ∈ [0,1].",
            "  Assign c(q) = clip(c_min + u(q)·(c_max - c_min), c_min, c_max), calibrated to match mean c.",
        ],
    )

    # Slide 7: Experimental protocol
    add_title_and_bullets(
        prs,
        "7. Strict Experimental Protocol & Fairness Controls",
        [
            "Zero Test Leakage: All weights (λ), normalization, T, and [c_min, c_max] tuned on DL19 only.",
            "Frozen DL19 Configs: c=100 → w=(0.4, 0.2, 0.4), min-max, T=1.0, c=[37, 117].",
            "                      c=50  → w=(0.5, 0.25, 0.25), min-max, T=1.0, c=[18, 58].",
            "Matched Compute: Average MonoT5-scored docs matched against fixed-budget baselines.",
            "Uncached GPU Evaluation: All 7 variants (BM25→MonoT5 + Ablations A–F) timed end-to-end.",
            "Statistical Significance: Paired t-test & Wilcoxon signed-rank test vs. QuAM_Laff.",
        ],
    )

    # Slide 8: Results and ablation table + figure
    sub100 = final_df[
        (final_df["budget_param"] == 100)
        & (final_df["method"].isin(["BM25_MonoT5", "A_QuAM_Laff", "D_Hybrid_Fixed", "G_RRF_Fast64_v2", "G2_RRF_Full_v2"]))
    ]
    headers = ["Dataset", "Method", "Avg Docs", "nDCG@10", "nDCG@100", "R(rel=2)@100", "Lat (ms/q)"]
    t_rows = []
    for _, r in sub100.iterrows():
        t_rows.append([
            r["dataset"], r["method"], f"{r['avg_docs_scored']:.2f}",
            f"{r['nDCG@10']:.4f}", f"{r['nDCG@c']:.4f}", f"{r['Recall@c']:.4f}",
            f"{r['latency_ms_per_query']:.1f}",
        ])
    add_table_slide(
        prs,
        "8. Main Results: Paper vs. QCHE v1 vs. QCHE v2 (c = 100)",
        headers,
        t_rows,
        note="QCHE v2 (RRF + FP16) reaches R@100=0.6380 on DL19 (+0.0445, p=0.0003) and 0.6982 on held-out DL20 (+0.0394, p=0.0297).",
    )

    # Slide 9: v1 vs v2 Comparison Visual
    add_figure_slide(
        prs,
        "9. Efficiency & Quality: QCHE v1 vs. QCHE v2 (RRF + FP16)",
        "v1_vs_v2_comparison.png",
        "RRF replaces outlier-sensitive min-max; FP16 & top-64 prefilter keep latency near QuAM_Laff (1616–1806 ms/q on DL20).",
    )

    # Slide 10: Conclusion and next steps
    add_title_and_bullets(
        prs,
        "10. Conclusions & Honest Findings",
        [
            "Reproduced Quam + Laff cleanly across DL19 & DL20 at c=50, 100, 1000 on RTX 3050.",
            "QCHE v2 (RRF + SetAff + BM25 + Dense + FP16) outperforms QuAM_Laff across all metrics:",
            "  → DL19 c=100 R@100: 0.5935 → 0.6380 (+4.45 pts, p=0.0003) | nDCG@100: 0.6396 → 0.6703.",
            "  → DL20 c=100 R@100: 0.6589 → 0.6982 (+3.94 pts, p=0.0297) | nDCG@10: 0.7027 → 0.7070.",
            "  → G_RRF_Fast64_v2 runs at 1615.5 ms/q on DL20 (even faster than A_QuAM_Laff's 1781.0 ms/q).",
            "Adaptive budget: Rank-Disagreement fixed v1's DL20 regression (0.6660 > 0.6589), though fixed RRF remains strongest.",
        ],
    )

    os.makedirs(os.path.dirname(OUT_PPTX), exist_ok=True)
    prs.save(OUT_PPTX)
    print(f"Saved 10-slide presentation -> {OUT_PPTX}")


if __name__ == "__main__":
    main()
