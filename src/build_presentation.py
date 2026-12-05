#!/usr/bin/env python3
"""
build_presentation.py
=====================
Generates a clean, widescreen (16:9) 15-slide conference presentation deck at
presentation/final_results.pptx populated strictly from verified project data,
configurations, and figures.
"""

import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
OUT_PPTX = os.path.join(PROJECT_ROOT, "presentation", "final_results.pptx")

# Color Palette
NAVY = RGBColor(0x16, 0x2C, 0x4E)
NAVY_DARK = RGBColor(0x0F, 0x1F, 0x38)
TEAL = RGBColor(0x0D, 0x73, 0x77)
TEAL_LIGHT = RGBColor(0xE8, 0xF4, 0xF4)
CORAL = RGBColor(0xC0, 0x40, 0x28)
CORAL_LIGHT = RGBColor(0xFC, 0xEF, 0xEC)
CARD_BG = RGBColor(0xF5, 0xF7, 0xFA)
CARD_BORDER = RGBColor(0xD3, 0xDD, 0xE8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CHARCOAL = RGBColor(0x1E, 0x24, 0x2B)
MUTED = RGBColor(0x52, 0x60, 0x6D)
ICE = RGBColor(0xB8, 0xD4, 0xE8)
ROW_ALT = RGBColor(0xF0, 0xF4, 0xF8)
GOLD_BG = RGBColor(0xFF, 0xF8, 0xE1)

FONT_MAIN = "Calibri"
TOTAL_SLIDES = 15


def new_blank_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def add_rect(slide, x, y, w, h, fill_rgb=None, border_rgb=None, border_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            shp.adjustments[0] = 0.04
        except Exception:
            pass
    if fill_rgb is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_rgb
    else:
        shp.fill.background()
    if border_rgb is not None:
        shp.line.color.rgb = border_rgb
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_textbox(slide, x, y, w, h, text="", font_size=13, bold=False, italic=False,
                color=CHARCOAL, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        p = tf.paragraphs[0]
        p.text = text
        p.alignment = align
        p.font.name = FONT_MAIN
        p.font.size = Pt(font_size)
        p.font.bold = bold
        p.font.italic = italic
        p.font.color.rgb = color
    return tb


def add_paragraphs(tf, items, font_size=13, color=CHARCOAL, space_after=5, bullet=True):
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if (idx == 0 and len(tf.paragraphs[0].text) == 0) else tf.add_paragraph()
        if isinstance(item, tuple):
            lead, rest = item
            p.space_after = Pt(space_after)
            r1 = p.add_run()
            r1.text = ("• " if bullet else "") + lead
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = color
        else:
            p.text = ("• " if bullet else "") + item
            p.space_after = Pt(space_after)
            p.font.name = FONT_MAIN
            p.font.size = Pt(font_size)
            p.font.color.rgb = color


def add_chrome(slide, slide_num, tag, title, takeaway, tag_color=TEAL):
    # Top bar
    add_rect(slide, 0, 0, 13.333, 0.08, fill_rgb=NAVY)

    # Tag pill
    pill = add_rect(slide, 0.55, 0.18, 2.45, 0.25, fill_rgb=tag_color, rounded=True)
    tf_p = pill.text_frame
    tf_p.margin_left = tf_p.margin_right = tf_p.margin_top = tf_p.margin_bottom = Inches(0)
    tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf_p.paragraphs[0]
    p.text = tag
    p.alignment = PP_ALIGN.CENTER
    p.font.name = FONT_MAIN
    p.font.size = Pt(9.5)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Title
    add_textbox(slide, 0.55, 0.45, 12.23, 0.44, title, font_size=22, bold=True, color=NAVY)
    # Subtitle / takeaway
    add_textbox(slide, 0.55, 0.89, 12.23, 0.28, takeaway, font_size=12, italic=False, color=MUTED)
    # Divider
    add_rect(slide, 0.55, 1.22, 12.23, 0.015, fill_rgb=CARD_BORDER)

    # Footer
    add_rect(slide, 0.55, 7.06, 12.23, 0.012, fill_rgb=CARD_BORDER)
    add_textbox(
        slide, 0.55, 7.11, 9.8, 0.28,
        "Adaptive IR with Query-Aware Document Expansion  |  Dhirubhai Ambani University (M.Tech. ICT)",
        font_size=9.5, color=MUTED,
    )
    add_textbox(
        slide, 11.2, 7.11, 1.58, 0.28,
        f"Slide {slide_num} / {TOTAL_SLIDES}",
        font_size=9.5, bold=True, color=NAVY, align=PP_ALIGN.RIGHT,
    )


def add_card(slide, x, y, w, h, header, items, bg=CARD_BG, border=CARD_BORDER,
             header_color=NAVY, font_size=12.5, space_after=5, bullet=True):
    add_rect(slide, x, y, w, h, fill_rgb=bg, border_rgb=border, border_pt=1.0, rounded=True)
    add_textbox(slide, x + 0.16, y + 0.10, w - 0.32, 0.34, header,
                font_size=14, bold=True, color=header_color)
    add_rect(slide, x + 0.16, y + 0.44, w - 0.32, 0.015, fill_rgb=border)
    tb = add_textbox(slide, x + 0.16, y + 0.52, w - 0.32, h - 0.62)
    add_paragraphs(tb.text_frame, items, font_size=font_size, color=CHARCOAL,
                   space_after=space_after, bullet=bullet)


def add_image_fit(slide, img_name, box_x, box_y, box_w, box_h):
    img_path = os.path.join(FIG_DIR, img_name)
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Missing figure: {img_path}")
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if box_w / box_h > aspect:
        h = box_h
        w = h * aspect
    else:
        w = box_w
        h = w / aspect
    x = box_x + (box_w - w) / 2.0
    y = box_y + (box_h - h) / 2.0
    slide.shapes.add_picture(img_path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def style_table(table, headers, rows, col_widths, font_size=10.5, highlight_rows=None, center_cols=None):
    highlight_rows = highlight_rows or set()
    center_cols = center_cols or set()
    for j, w in enumerate(col_widths):
        table.columns[j].width = Inches(w)

    for j, h_text in enumerate(headers):
        c = table.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.text = str(h_text)
        for p in c.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER if j in center_cols else PP_ALIGN.LEFT
            p.font.name = FONT_MAIN
            p.font.size = Pt(font_size)
            p.font.bold = True
            p.font.color.rgb = WHITE

    for i, row in enumerate(rows, start=1):
        is_hl = (i - 1) in highlight_rows
        bg = TEAL_LIGHT if is_hl else (ROW_ALT if i % 2 == 0 else WHITE)
        for j, val in enumerate(row):
            c = table.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = bg
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.text = str(val)
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if j in center_cols else PP_ALIGN.LEFT
                p.font.name = FONT_MAIN
                p.font.size = Pt(font_size)
                p.font.bold = is_hl
                p.font.color.rgb = TEAL if (is_hl and j in (1, 5)) else CHARCOAL


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # =========================================================================
    # SLIDE 1: Cover Slide
    # =========================================================================
    s1 = new_blank_slide(prs)
    add_rect(s1, 0, 0, 13.333, 7.5, fill_rgb=NAVY)
    add_rect(s1, 0, 0, 0.22, 7.5, fill_rgb=TEAL)
    add_rect(s1, 0.22, 6.65, 13.113, 0.85, fill_rgb=NAVY_DARK)

    pill = add_rect(s1, 0.85, 0.85, 4.7, 0.36, fill_rgb=TEAL, rounded=True)
    pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = pill.text_frame.paragraphs[0]
    p.text = "M.TECH. ICT (MACHINE LEARNING)  •  FINAL PROJECT"
    p.alignment = PP_ALIGN.CENTER
    p.font.name = FONT_MAIN
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = WHITE

    add_textbox(
        s1, 0.85, 1.55, 11.6, 1.55,
        "Adaptive Information Retrieval with\nQuery-Aware Document Expansion",
        font_size=36, bold=True, color=WHITE,
    )
    add_textbox(
        s1, 0.85, 3.25, 11.6, 0.75,
        "Empirical Audit of Quam (WSDM 2025) & Query-Confidence-Guided Hybrid Expansion (QCHE)",
        font_size=17, color=ICE,
    )
    add_rect(s1, 0.85, 4.05, 3.2, 0.04, fill_rgb=TEAL)

    # Author cards
    for idx, (name, sid, email, gh) in enumerate([
        ("Het Monpara", "Student ID: 202511016", "202511016@dau.ac.in", "GitHub: @het2518"),
        ("Kunj Shah", "Student ID: 202511031", "202511031@dau.ac.in", "GitHub: @Kunjshah06"),
    ]):
        cx = 0.85 + idx * 5.9
        add_rect(s1, cx, 4.45, 5.5, 1.65, fill_rgb=NAVY_DARK, border_rgb=TEAL, border_pt=1.2, rounded=True)
        add_textbox(s1, cx + 0.25, 4.62, 5.0, 0.38, name, font_size=19, bold=True, color=WHITE)
        add_textbox(s1, cx + 0.25, 5.02, 5.0, 0.30, f"{sid}   |   {gh}", font_size=13, color=ICE)
        add_textbox(s1, cx + 0.25, 5.36, 5.0, 0.30, email, font_size=13, color=ICE)

    add_textbox(
        s1, 0.85, 6.88, 7.5, 0.35,
        "Dhirubhai Ambani University  |  Repository: github.com/Het2518/QUAM_Information_Retrival",
        font_size=12, color=ICE,
    )
    add_textbox(s1, 10.5, 6.88, 2.0, 0.35, "December 2026", font_size=12, bold=True, color=WHITE, align=PP_ALIGN.RIGHT)

    # =========================================================================
    # SLIDE 2: Problem & Motivation
    # =========================================================================
    s2 = new_blank_slide(prs)
    add_chrome(
        s2, 2, "PROBLEM",
        "The Retrieve-then-Rerank Recall Ceiling",
        "Static two-stage cascades discard relevant passages outside top-c before the cross-encoder ever sees them.",
        tag_color=CORAL,
    )

    # 5-step horizontal pipeline diagram
    steps = [
        ("MS MARCO Corpus", "8.84M passages\nOffline collection", NAVY, WHITE),
        ("Stage-1: Okapi BM25", "Retrieves N = 1,000\nMilliseconds (lexical)", NAVY, WHITE),
        ("Static Cutoff (Top-c)", "Only c = 50 or 100\nFixed prefix kept", TEAL, WHITE),
        ("Stage-2: MonoT5", "Cross-encoder rerank\nAccurate but slow", TEAL, WHITE),
        ("Hard Recall Ceiling", "Missed relevant docs\nnever inspected!", CORAL, WHITE),
    ]
    for i, (head, sub, fill_c, txt_c) in enumerate(steps):
        bx = 0.55 + i * 2.52
        box = add_rect(s2, bx, 1.48, 2.18, 1.20, fill_rgb=fill_c, rounded=True)
        add_textbox(s2, bx + 0.08, 1.58, 2.02, 0.38, head, font_size=12.5, bold=True, color=txt_c, align=PP_ALIGN.CENTER)
        add_textbox(s2, bx + 0.08, 1.98, 2.02, 0.58, sub, font_size=11, color=ICE if fill_c != CORAL else WHITE, align=PP_ALIGN.CENTER)
        if i < 4:
            arr = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(bx + 2.22), Inches(1.94), Inches(0.25), Inches(0.26))
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()

    add_card(
        s2, 0.55, 2.95, 5.95, 3.85,
        "Why Static Two-Stage Retrieval Falls Short",
        [
            ("Vocabulary Mismatch: ", "BM25 relies on exact inverted-index term matches and misses paraphrases or medical/technical synonyms."),
            ("Cross-Encoder Cost: ", "MonoT5 computes full token-level attention over (q, d), limiting inference budgets to c <= 100 on GPU."),
            ("Irrecoverable Loss: ", "At c = 100 on TREC DL19, static BM25 → MonoT5 captures only 0.4884 R(rel=2)@100—over half of relevant passages are missed."),
        ],
        bg=CARD_BG, border=CARD_BORDER, header_color=NAVY, font_size=13.5, space_after=10,
    )
    add_card(
        s2, 6.80, 2.95, 5.98, 3.85,
        "Adaptive Expansion & Project Scope",
        [
            ("Cluster Hypothesis (1971): ", "Closely related passages in a corpus tend to satisfy the same information need."),
            ("Inference-Time Expansion: ", "Rather than rewriting passage text offline (e.g., Doc2Query), corpus-graph adaptive retrieval dynamically expands which unread neighbours enter the MonoT5 budget."),
            ("Project Objective: ", "Faithfully reproduce Quam (WSDM 2025), diagnose why it still fails on specific queries, and fix frontier selection with zero graph retraining."),
        ],
        bg=TEAL_LIGHT, border=TEAL, header_color=TEAL, font_size=13.5, space_after=10,
    )

    # =========================================================================
    # SLIDE 3: Base Paper Approach (GAR & Quam)
    # =========================================================================
    s3 = new_blank_slide(prs)
    add_chrome(
        s3, 3, "BASE PAPER",
        "Corpus-Graph Adaptive Re-Ranking: GAR vs. Quam",
        "Alternating MonoT5 batches between initial BM25 pool P₀ and dynamic graph frontier F dissolves the static top-c ceiling.",
        tag_color=NAVY,
    )

    add_rect(s3, 0.55, 1.42, 12.23, 1.15, fill_rgb=NAVY, rounded=True)
    add_textbox(s3, 0.78, 1.50, 11.75, 0.34, "Iterative Alternation Protocol (Batch Size b = 16, Budget c ∈ {50, 100, 1000})",
                font_size=14, bold=True, color=ICE)
    add_textbox(
        s3, 0.78, 1.88, 11.75, 0.58,
        "Even Rounds (t = 0, 2, ...): Score top-b unscored passages from BM25 pool P₀   ⇄   "
        "Odd Rounds (t = 1, 3, ...): Score top-b neighbours from Frontier F   →   Update seed set S & repeat until |scored| = c.",
        font_size=13, color=WHITE,
    )

    add_card(
        s3, 0.55, 2.80, 5.95, 4.00,
        "GAR (MacAvaney et al., CIKM 2022)",
        [
            ("Corpus Graph G_c: ", "Offline k-NN graph (k = 16) built using BM25 document-to-document lexical similarity."),
            ("Expansion Rule: ", "Expands neighbours of every document in the newly scored batch B_t."),
            ("Frontier Scoring: ", "Uses unaccumulated single-source max: F_GAR(d) = max_{d'∈src(d)} M_θ(q, d')."),
            ("Limitation: ", "Ignores graph edge strength and treats all scored parents equally."),
        ],
        bg=CARD_BG, border=CARD_BORDER, header_color=NAVY, font_size=13, space_after=10,
    )
    add_card(
        s3, 6.80, 2.80, 5.98, 4.00,
        "Quam (Rathee et al., WSDM 2025 — Source Paper)",
        [
            ("Learned Affinity Graph G_a: ", "Trains a BERT cross-encoder (Laff) over pseudo-positive pairs to predict edge weights f(d, d')."),
            ("Elite Seed Restriction: ", "Expands only newly promoted passages entering top-s seed set S (s ∈ {10, 30, 300})."),
            ("SetAff Scoring: ", "Aggregates Laff edge probabilities modulated by softmax seed confidence across S:"),
            ("Formula: ", "SetAff(d, S) = Σ_{d'∈S} softmax(M_θ(q, d')) · f(d, d')."),
        ],
        bg=TEAL_LIGHT, border=TEAL, header_color=TEAL, font_size=13, space_after=10,
    )

    # =========================================================================
    # SLIDE 4: Phase 1 Reproduction (30 Runs)
    # =========================================================================
    s4 = new_blank_slide(prs)
    add_chrome(
        s4, 4, "REPRODUCTION",
        "Complete 30-Run Baseline Audit Across DL19 & DL20",
        "Fresh GPU execution reproduces every ranking trend reported in Quam (WSDM 2025) across budgets c ∈ {50, 100, 1000}.",
        tag_color=TEAL,
    )

    add_image_fit(s4, "recall_vs_budget.png", 0.55, 1.38, 7.75, 5.45)

    add_card(
        s4, 8.55, 1.38, 4.23, 5.45,
        "30-Run Reproduction Findings",
        [
            ("Full Matrix: ", "5 pipelines (BM25→MonoT5, GAR, QuAM, GAR_Laff, QuAM_Laff) × 3 budgets × 2 benchmarks = 30 fresh RTX 3050 runs."),
            ("Platform Adaptation: ", "Terrier stemmed BM25 (k₁=1.2, b=0.75) replaces Linux-only PISA (k₁=0.9, b=0.4), explaining minor 0.5–2.1 pt offsets."),
            ("Trends Confirmed: ", "Adaptive traversal beats static BM25→MonoT5 by +7.12 to +11.85 pts R@c on DL19."),
            ("Graph Quality: ", "SetAff beats GAR on G_c; Laff weights (G_a) boost both GAR and QuAM."),
            ("Best Baseline: ", "QuAM_Laff leads all 6 dataset-budget pairs (0.5935 DL19, 0.6589 DL20 at c=100)."),
        ],
        bg=CARD_BG, border=CARD_BORDER, header_color=NAVY, font_size=12, space_after=7,
    )

    # =========================================================================
    # SLIDE 5: Phase 2 Failure Discovery on DL19
    # =========================================================================
    s5 = new_blank_slide(prs)
    add_chrome(
        s5, 5, "ERROR DIAGNOSIS",
        "Query-Level Audit on DL19 (c=100): Why Quam Occasionally Fails",
        "While QuAM_Laff rescues 30/43 queries, unanchored SetAff drifts off-aspect on 5/43 queries (displacing 121 relevant passages).",
        tag_color=CORAL,
    )

    # 3 KPI Cards
    kpis = [
        ("30 / 43 Queries Improved", "+317 rel≥2 passages rescued vs. BM25→MonoT5", TEAL_LIGHT, TEAL),
        ("8 / 43 Queries Tied", "Identical recall vs. static baseline", CARD_BG, NAVY),
        ("5 / 43 Queries Regressed", "-121 rel≥2 passages lost due to drift!", CORAL_LIGHT, CORAL),
    ]
    for idx, (k_t, k_s, bg_c, bd_c) in enumerate(kpis):
        kx = 0.55 + idx * 4.18
        add_rect(s5, kx, 1.38, 3.88, 0.88, fill_rgb=bg_c, border_rgb=bd_c, border_pt=1.2, rounded=True)
        add_textbox(s5, kx + 0.14, 1.46, 3.60, 0.34, k_t, font_size=15, bold=True, color=bd_c, align=PP_ALIGN.CENTER)
        add_textbox(s5, kx + 0.14, 1.82, 3.60, 0.36, k_s, font_size=11.5, color=CHARCOAL, align=PP_ALIGN.CENTER)

    add_card(
        s5, 0.55, 2.45, 4.65, 4.40,
        "Root Causes Found in Audit",
        [
            ("Missing Query Anchor: ", "SetAff(d, S) depends solely on doc-to-doc edges f(d, d') and seed softmax—never checks whether candidate d satisfies query q."),
            ("Aspect Drift: ", "Broad entity overview seeds pull encyclopedic hubs into F, exhausting MonoT5 budget on off-aspect passages."),
            ("Weak-Seed Trap: ", "When Stage-1 BM25 fails completely (0.000 recall), local graph hops remain stranded off-topic."),
            ("Saturated Entropy: ", "Warm-up MonoT5 logits stay in [-3.0, -0.005], compressing T=1 entropy into [0.76, 1.00]."),
        ],
        bg=CORAL_LIGHT, border=CORAL, header_color=CORAL, font_size=12, space_after=8,
    )

    t_shape = s5.shapes.add_table(8, 4, Inches(5.40), Inches(2.45), Inches(7.38), Inches(4.40))
    style_table(
        t_shape.table,
        ["Category", "QID / DL19 Query", "BM25 → QuAM", "Mechanism"],
        [
            ["Major Rescue", "833860: most popular food in switzerland", "0.333 → 0.833", "+21 rescued via Swiss cuisine cluster"],
            ["Lexical Rescue", "1106007: define visceral", "0.268 → 0.585", "+13 anatomical neighbours recovered"],
            ["Full Recall", "1037798: who is robert gray", "0.571 → 1.000", "Surfaces all +3 remaining hits"],
            ["Aspect Drift", "1113437: physical description of spruce", "0.240 → 0.120", "Drifts to broad Picea taxonomy (-3)"],
            ["Aspect Drift", "1112341: daily life of thai people", "0.151 → 0.101", "Broad Thailand hubs drop qualifier (-6)"],
            ["Aspect Drift", "47923: axon terminals definition", "0.415 → 0.366", "Neuron morphology hubs crowd out def (-2)"],
            ["Weak Seed", "1121709: what are the three percenters", "0.000 → 0.000", "BM25 seeds 'percent' math; stranded"],
        ],
        [1.25, 2.55, 1.25, 2.33],
        font_size=10,
        center_cols={2},
    )

    # =========================================================================
    # SLIDE 6: Proposed Method QCHE-v1
    # =========================================================================
    s6 = new_blank_slide(prs)
    add_chrome(
        s6, 6, "METHODOLOGY v1",
        "Query-Anchored Hybrid Frontier Selection (QCHE-v1)",
        "Re-anchor frontier candidates to query intent at inference time without modifying the Laff graph Gₐ or MonoT5 weights.",
        tag_color=TEAL,
    )

    add_rect(s6, 0.55, 1.40, 12.23, 0.96, fill_rgb=NAVY, rounded=True)
    add_textbox(s6, 0.78, 1.47, 11.75, 0.30, "QCHE-v1 Hybrid Frontier Scoring Functional (Evaluated on d ∈ F at every odd step)",
                font_size=12.5, bold=True, color=ICE)
    add_textbox(
        s6, 0.78, 1.82, 11.75, 0.42,
        "H_v1(q, d, S)  =  λ₁ · Norm(SetAff(d, S))   +   λ₂ · Norm(BM25_lex(q, d))   +   λ₃ · Norm(cos(e(q), e(d)))",
        font_size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
    )

    sigs = [
        ("Signal 1: Graph SetAff", "λ₁", [
            ("Source: ", "Precomputed Laff graph Gₐ (k=16)."),
            ("Role: ", "Preserves Quam's strong cluster-level rescues across semantically linked passages."),
        ], CARD_BG, NAVY),
        ("Signal 2: Corpus-IDF BM25", "λ₂", [
            ("Source: ", "Exact Terrier index parameters (N=8.84M, avgdl, k₁=1.2, b=0.75, PorterStemmer)."),
            ("Role: ", "Locks onto explicit query constraints ('daily life', 'physical description') missed by SetAff."),
        ], TEAL_LIGHT, TEAL),
        ("Signal 3: bge-small Cosine", "λ₃", [
            ("Source: ", "Compact 133 MB bi-encoder (BAAI/bge-small-en-v1.5, 384-d L2-normalized)."),
            ("Role: ", "Recovers semantic paraphrases even when exact query words differ."),
        ], TEAL_LIGHT, TEAL),
    ]
    for idx, (sh, ssub, sitems, sbg, scol) in enumerate(sigs):
        sx = 0.55 + idx * 4.18
        add_card(s6, sx, 2.55, 3.88, 2.45, f"{sh} [{ssub}]", sitems, bg=sbg, border=scol, header_color=scol, font_size=12, space_after=8)

    add_card(
        s6, 0.55, 5.20, 12.23, 1.65,
        "Bottlenecks Discovered After Evaluating QCHE-v1",
        [
            ("Outlier Skew in Min-Max Scaling: ", "A single well-connected graph hub with an extreme SetAff value compresses all remaining min-max candidate scores toward 0."),
            ("FP32 GPU Encoding Cost: ", "Running bge-small-en-v1.5 in FP32 across hundreds of frontier neighbours adds +707.6 ms/query latency on DL19 (c=100)."),
        ],
        bg=CORAL_LIGHT, border=CORAL, header_color=CORAL, font_size=12.5, space_after=6,
    )

    # =========================================================================
    # SLIDE 7: Final Method QCHE-v2
    # =========================================================================
    s7 = new_blank_slide(prs)
    add_chrome(
        s7, 7, "METHODOLOGY v2",
        "Scale-Invariant RRF, CUDA FP16 & Two-Stage Prefiltering",
        "QCHE-v2 replaces outlier-sensitive min-max scaling with Reciprocal Rank Fusion and eliminates FP32 latency overhead.",
        tag_color=TEAL,
    )

    add_rect(s7, 0.55, 1.40, 12.23, 0.96, fill_rgb=TEAL, rounded=True)
    add_textbox(s7, 0.78, 1.47, 11.75, 0.30, "QCHE-v2 Weighted Reciprocal Rank Fusion (Tuned on DL19: λ = (0.35, 0.15, 0.50), k_rrf ∈ {10, 20})",
                font_size=12.5, bold=True, color=TEAL_LIGHT)
    add_textbox(
        s7, 0.78, 1.82, 11.75, 0.42,
        "H_v2(q, d, S)  =  λ₁ / (k_rrf + r_SetAff(d))   +   λ₂ / (k_rrf + r_BM25(d))   +   λ₃ / (k_rrf + r_Dense(d))",
        font_size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
    )

    add_card(
        s7, 0.55, 2.58, 3.90, 4.25,
        "1. Min-Max → Weighted RRF",
        [
            ("Outlier Immunity: ", "Uses tie-aware descending ranks r_•(d) ∈ {1..|F|} instead of uncalibrated raw scores."),
            ("Balanced Aggregation: ", "Prevents dominant SetAff graph hubs from drowning out exact BM25 and dense cosine signals."),
            ("Tuning Simplicity: ", "Clean rank-decay parameter k_rrf=10 (Full) and k_rrf=20 (Fast64) tuned solely on DL19."),
        ],
        bg=CARD_BG, border=CARD_BORDER, header_color=NAVY, font_size=12.5, space_after=8,
    )
    add_card(
        s7, 4.71, 2.58, 3.90, 4.25,
        "2. FP16 Autocast & Prefilter-K",
        [
            ("CUDA FP16 Precision: ", "Bi-encoder executes under torch.amp.autocast('cuda', float16), cutting DL20 overhead to +24.6 ms/q."),
            ("Fast64 Variant (K_pf = 64): ", "CPU prefilter trims F to top-64 using fast SetAff + BM25 before GPU encoding."),
            ("Full Variant (K_pf = None): ", "Scores the entire frontier in FP16 so unprefiltered semantic hits remain reachable."),
        ],
        bg=TEAL_LIGHT, border=TEAL, header_color=TEAL, font_size=12.5, space_after=8,
    )
    add_card(
        s7, 8.87, 2.58, 3.91, 4.25,
        "3. Component B: Budget Upgrade",
        [
            ("v1 Entropy Issue: ", "Warm-up MonoT5 entropy u_ent clusters tightly in [0.75, 1.00] and shifts downward on DL20."),
            ("v2 Rank Disagreement: ", "Uses Spearman ρ between BM25 input order and warm-up MonoT5 scores: u_dis = clip((1 - ρ)/2, 0, 1)."),
            ("Dynamic Range: ", "Spreads cleanly over [0.05, 0.80] across bounds [89, 119] calibrated on DL19."),
        ],
        bg=CARD_BG, border=CARD_BORDER, header_color=NAVY, font_size=12.5, space_after=8,
    )

    # =========================================================================
    # SLIDE 8: End-to-End Architecture & Engineering
    # =========================================================================
    s8 = new_blank_slide(prs)
    add_chrome(
        s8, 8, "ARCHITECTURE",
        "End-to-End QCHE Architecture & Engineering Controls",
        "Strict isolation from upstream QUAM/GAR baselines with fair cache flushing and numerically safe softmax.",
        tag_color=NAVY,
    )

    # Custom Architecture Flowchart (clean vector diagram inside PPTX)
    # Row 1: Main Loop
    arch_row1 = [
        (0.55, 1.65, 2.15, 0.90, "Query q + MS MARCO\n8.84M Passages", NAVY),
        (3.05, 1.65, 2.25, 0.90, "Terrier BM25 Stage-1\nInitial Pool R₀ (N=1000)", NAVY),
        (5.65, 1.65, 2.30, 0.90, "Alternation Loop\nt mod 2 Controller", CORAL),
        (8.30, 1.65, 2.25, 0.90, "MonoT5 Base (GPU)\nBatch b = 16", NAVY),
        (10.90, 1.65, 1.88, 0.90, "Sorted R₁(q)\nBackfill (≤ c)", TEAL),
    ]
    for idx, (ax, ay, aw, ah, atxt, acol) in enumerate(arch_row1):
        b = add_rect(s8, ax, ay, aw, ah, fill_rgb=acol, rounded=True)
        add_textbox(s8, ax + 0.06, ay + 0.12, aw - 0.12, ah - 0.24, atxt, font_size=11.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        if idx < 4:
            nx = arch_row1[idx + 1][0]
            arr = s8.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(ax + aw + 0.04), Inches(1.98), Inches(nx - (ax + aw) - 0.08), Inches(0.24))
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()

    # Budget controller top pill
    add_rect(s8, 5.15, 3.00, 3.30, 0.62, fill_rgb=CORAL_LIGHT, border_rgb=CORAL, border_pt=1.0, rounded=True)
    add_textbox(s8, 5.20, 3.04, 3.20, 0.54, "Optional Comp. B: Budget Controller\nEntropy (v1) / Rank Disagree (v2)", font_size=10.5, bold=True, color=CORAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # Row 2: Frontier Expansion Layer
    add_rect(s8, 0.55, 3.92, 2.85, 0.88, fill_rgb=TEAL_LIGHT, border_rgb=TEAL, border_pt=1.2, rounded=True)
    add_textbox(s8, 0.60, 3.98, 2.75, 0.76, "LexicalBM25Scorer\nExact Terrier IDF + Stem", font_size=11.5, bold=True, color=TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_rect(s8, 3.70, 3.92, 2.85, 0.88, fill_rgb=TEAL_LIGHT, border_rgb=TEAL, border_pt=1.2, rounded=True)
    add_textbox(s8, 3.75, 3.98, 2.75, 0.76, "DenseCosineScorer (FP16)\nbge-small-en-v1.5 + Prefilter-K", font_size=11.5, bold=True, color=TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_rect(s8, 6.85, 3.92, 2.95, 0.88, fill_rgb=GOLD_BG, border_rgb=CORAL, border_pt=1.4, rounded=True)
    add_textbox(s8, 6.90, 3.98, 2.85, 0.76, "Hybrid Frontier Selector F\nMin-Max (v1) or RRF (v2)", font_size=11.5, bold=True, color=CHARCOAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_rect(s8, 10.10, 3.92, 2.68, 0.88, fill_rgb=TEAL_LIGHT, border_rgb=TEAL, border_pt=1.2, rounded=True)
    add_textbox(s8, 10.15, 3.98, 2.58, 0.76, "Top-s Seeds S + Laff Gₐ\nMax-Shifted SetAff (k=16)", font_size=11.5, bold=True, color=TEAL, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # Bottom Engineering Cards
    eng_cards = [
        ("Strict Baseline Isolation", [
            ("Clean Separation: ", "Original QUAM and GAR modules remain 100% unmodified."),
            ("Zero Interference: ", "Paired statistical comparisons run over identical Stage-1 candidate pools (including DL20 qid 1105792)."),
        ]),
        ("Fair Latency & Caching", [
            ("CachedTextLookup: ", "Keeps MS MARCO docstore open with 200K-entry cache across scorers."),
            ("Uncached Benchmarks: ", "Per-query _score_cache and embedding caches explicitly flushed before every method."),
        ]),
        ("Verification & Safety", [
            ("Max-Shifted Softmax: ", "Prevents exponentiation overflow during SetAff aggregation."),
            ("CPU Unit Tests: ", "Verifies entropy bounds, constant-vector safety, RRF ties, Spearman ρ, and prefilter limits."),
        ]),
    ]
    for idx, (eh, eitems) in enumerate(eng_cards):
        add_card(s8, 0.55 + idx * 4.18, 5.08, 3.88, 1.80, eh, eitems, bg=CARD_BG, border=CARD_BORDER, header_color=NAVY, font_size=11.5, space_after=5)

    # =========================================================================
    # SLIDE 9: Experimental Setup & Zero-Leakage Protocol
    # =========================================================================
    s9 = new_blank_slide(prs)
    add_chrome(
        s9, 9, "SETUP & PROTOCOL",
        "Zero-Leakage Evaluation Setup & Frozen DL19 Configurations",
        "All hyperparameters were tuned exclusively on TREC DL19 (43 queries) and frozen before touching held-out DL20 (54 queries).",
        tag_color=NAVY,
    )

    add_card(
        s9, 0.55, 1.42, 5.10, 5.42,
        "Datasets, Models & Hardware",
        [
            ("Corpus: ", "MS MARCO Passage (8,841,823 passages); graphs G_c and G_a limited to k=16 neighbours."),
            ("Validation Split: ", "TREC DL19 (trec-dl-2019/judged, 43 queries) used solely for failure audit & tuning."),
            ("Held-Out Test Split: ", "TREC DL20 (trec-dl-2020/judged, 54 queries; 53/54 non-empty across all runs)."),
            ("Cross-Encoder: ", "castorini/monot5-base-msmarco, batch b=16, seed=1234, top-s ∈ {10, 30, 300}."),
            ("Hardware: ", "NVIDIA GeForce RTX 3050 A Laptop GPU (4,094 MB VRAM), PyTerrier 1.1.2, PyTorch 2.6."),
            ("Metrics & Stats: ", "nDCG@10, nDCG@c, R(rel=2)@c; two-sided paired t-test & Wilcoxon signed-rank vs. QuAM_Laff."),
        ],
        bg=CARD_BG, border=CARD_BORDER, header_color=NAVY, font_size=12, space_after=7,
    )

    t9 = s9.shapes.add_table(6, 5, Inches(5.88), Inches(1.42), Inches(6.90), Inches(3.75))
    style_table(
        t9.table,
        ["Frozen Config (DL19)", "Fusion / Budget", "(λ₁, λ₂, λ₃)", "Prefilter / k_rrf", "Bounds [c_min, c_max]"],
        [
            ["QCHE-v1 (c=50)", "Min-Max / Entropy", "(0.50, 0.25, 0.25)", "—", "[18, 58]  (49.72)"],
            ["QCHE-v1 (c=100)", "Min-Max / Entropy", "(0.40, 0.20, 0.40)", "—", "[37, 117]  (100.28)"],
            ["QCHE-v2 Fast64", "RRF / Fixed", "(0.35, 0.15, 0.50)", "K_pf=64, k_rrf=20", "Fixed 100  (100.00)"],
            ["QCHE-v2 Full", "RRF / Fixed", "(0.35, 0.15, 0.50)", "None, k_rrf=10", "Fixed 100  (100.00)"],
            ["QCHE-v2 Disagree", "RRF / Rank Disagree", "(0.35, 0.15, 0.50)", "K_pf=64, k_rrf=20", "[89, 119]  (99.98)"],
        ],
        [1.50, 1.50, 1.35, 1.30, 1.25],
        font_size=10.5,
        highlight_rows={3},
        center_cols={2, 3, 4},
    )

    add_card(
        s9, 5.88, 5.32, 6.90, 1.52,
        "Zero-Leakage Enforcement",
        [
            ("Frozen JSON Guards: ", "Runner scripts export DL19-tuned configs as JSON and raise an explicit runtime error if DL20 evaluation is attempted without a frozen config file."),
        ],
        bg=TEAL_LIGHT, border=TEAL, header_color=TEAL, font_size=12, space_after=4,
    )

    # =========================================================================
    # SLIDE 10: QCHE-v1 Ablations
    # =========================================================================
    s10 = new_blank_slide(prs)
    add_chrome(
        s10, 10, "v1 ABLATION",
        "QCHE-v1 Component Ablation at Budgets c=50 and c=100",
        "Hybrid frontier selection consistently lifts held-out DL20 recall, whereas standalone warm-up entropy budgeting degrades it.",
        tag_color=TEAL,
    )

    add_image_fit(s10, "ablation.png", 0.75, 1.35, 11.80, 4.45)

    ab_cards = [
        ("Complementary Anchors", "B_QuAM_BM25 guards top-10 precision via exact term match; C_QuAM_Dense drives deep recall gains.", TEAL_LIGHT, TEAL),
        ("Hybrid Fixed Wins Both Budgets", "D_Hybrid_Fixed lifts DL20 R@50 by +1.79 pts (p=0.0372) and R@100 by +1.65 pts (p=0.0447) at matched compute.", TEAL_LIGHT, TEAL),
        ("Entropy Budget Regresses on DL20", "E_QuAM_AdaptBudget drops DL20 R@100 (0.6436 vs. 0.6589, p=0.0281) as mean entropy shifts 0.792 → 0.751.", CORAL_LIGHT, CORAL),
    ]
    for idx, (ah, at, abg, abd) in enumerate(ab_cards):
        ax = 0.55 + idx * 4.18
        add_rect(s10, ax, 5.90, 3.88, 1.02, fill_rgb=abg, border_rgb=abd, border_pt=1.0, rounded=True)
        add_textbox(s10, ax + 0.12, 5.95, 3.64, 0.28, ah, font_size=12, bold=True, color=abd)
        add_textbox(s10, ax + 0.12, 6.24, 3.64, 0.64, at, font_size=11, color=CHARCOAL)

    # =========================================================================
    # SLIDE 11: Main Results Table (Paper vs QCHE-v1 vs QCHE-v2)
    # =========================================================================
    s11 = new_blank_slide(prs)
    add_chrome(
        s11, 11, "MAIN RESULTS",
        "Head-to-Head GPU Benchmark: Paper Baseline vs. QCHE-v1 vs. QCHE-v2",
        "QCHE-v2 (G2_RRF_Full_v2) outperforms QuAM_Laff significantly on both DL19 (+4.45 pts) and held-out DL20 (+3.94 pts).",
        tag_color=TEAL,
    )

    t11 = s11.shapes.add_table(11, 9, Inches(0.55), Inches(1.36), Inches(12.23), Inches(4.32))
    style_table(
        t11.table,
        ["Dataset", "Method", "Avg Docs", "nDCG@10", "nDCG@100", "R(rel=2)@100", "t-test p", "Wilcoxon p", "Latency (ms/q)"],
        [
            ["DL19", "A_QuAM_Laff (Paper)", "100.00", "0.7277", "0.6396", "0.5935", "—", "—", "1488.5"],
            ["DL19", "D_Hybrid_v1 (Min-Max)", "100.00", "0.7210", "0.6556", "0.6226", "0.0009***", "0.0002***", "2196.1"],
            ["DL19", "G_RRF_Fast64_v2", "100.00", "0.7288", "0.6669", "0.6312", "0.0012**", "0.0001***", "1652.1"],
            ["DL19", "G2_RRF_Full_v2 (Best)", "100.00", "0.7268", "0.6703", "0.6380", "0.0003***", "0.0002***", "1982.5"],
            ["DL19", "H_RRF_Disagree_v2", "99.98", "0.7288", "0.6649", "0.6300", "0.0017**", "0.0002***", "1894.1"],
            ["DL20", "A_QuAM_Laff (Paper)", "98.15", "0.7027", "0.6358", "0.6589", "—", "—", "1781.0"],
            ["DL20", "D_Hybrid_v1 (Min-Max)", "98.15", "0.7090", "0.6438", "0.6754", "0.1214", "0.0447*", "2005.7"],
            ["DL20", "G_RRF_Fast64_v2", "98.15", "0.7016", "0.6422", "0.6670", "0.3717", "0.2086", "1615.5"],
            ["DL20", "G2_RRF_Full_v2 (Best)", "98.15", "0.7070", "0.6529", "0.6982", "0.0297*", "0.0565", "1805.6"],
            ["DL20", "H_RRF_Disagree_v2", "97.20", "0.7014", "0.6413", "0.6660", "0.4764", "0.1943", "1601.4"],
        ],
        [0.85, 2.35, 1.05, 1.15, 1.18, 1.45, 1.35, 1.40, 1.45],
        font_size=10.5,
        highlight_rows={3, 8},
        center_cols={0, 2, 3, 4, 5, 6, 7, 8},
    )

    add_rect(s11, 0.55, 5.84, 5.95, 1.05, fill_rgb=NAVY, rounded=True)
    add_textbox(s11, 0.72, 5.90, 5.60, 0.30, "DL19 Validation Gain (G2_RRF_Full_v2 vs. Paper)", font_size=12.5, bold=True, color=ICE)
    add_textbox(s11, 0.72, 6.22, 5.60, 0.58, "R(rel=2)@100: 0.5935 → 0.6380 (+4.45 pts, p = 0.0003)   |   nDCG@100: +3.07 pts", font_size=13, bold=True, color=WHITE)

    add_rect(s11, 6.83, 5.84, 5.95, 1.05, fill_rgb=TEAL, rounded=True)
    add_textbox(s11, 7.00, 5.90, 5.60, 0.30, "Held-Out DL20 Generalization (Zero Tuning Leakage)", font_size=12.5, bold=True, color=TEAL_LIGHT)
    add_textbox(s11, 7.00, 6.22, 5.60, 0.58, "R(rel=2)@100: 0.6589 → 0.6982 (+3.94 pts, p = 0.0297)   |   Only +24.6 ms/q overhead", font_size=13, bold=True, color=WHITE)

    # =========================================================================
    # SLIDE 12: Latency vs Recall Pareto Frontier
    # =========================================================================
    s12 = new_blank_slide(prs)
    add_chrome(
        s12, 12, "EFFICIENCY",
        "Latency vs. Recall Trade-Off at Budget c = 100",
        "FP16 dense encoding cuts latency dramatically: Fast64 beats baseline speed, while Full achieves peak recall at +24.6 ms/q.",
        tag_color=NAVY,
    )

    add_image_fit(s12, "v1_vs_v2_pareto.png", 0.75, 1.36, 11.80, 4.42)

    p_cards = [
        ("FP16 Speedup vs. v1", "Moving bi-encoder inference to FP16 cuts DL19 overhead from +707.6 ms/q (v1) to +494.0 ms/q and narrows DL20 overhead to +24.6 ms/q.", TEAL_LIGHT, TEAL),
        ("Fast64 Outruns Baseline", "Two-stage prefiltering (K_pf=64) runs in 1615.5 ms/q on DL20 (faster than QuAM_Laff's 1781.0 ms/q) while lifting recall.", CARD_BG, NAVY),
        ("Why Full Wins Recall (+3.12 pts)", "Scoring all frontier candidates in FP16 discovers semantic matches omitted from the top-64 lexical+graph prefix.", TEAL_LIGHT, TEAL),
    ]
    for idx, (ph, pt, pbg, pbd) in enumerate(p_cards):
        px = 0.55 + idx * 4.18
        add_rect(s12, px, 5.90, 3.88, 1.02, fill_rgb=pbg, border_rgb=pbd, border_pt=1.0, rounded=True)
        add_textbox(s12, px + 0.12, 5.95, 3.64, 0.28, ph, font_size=12, bold=True, color=pbd)
        add_textbox(s12, px + 0.12, 6.24, 3.64, 0.64, pt, font_size=10.8, color=CHARCOAL)

    # =========================================================================
    # SLIDE 13: Aspect-Drift Recovery Case Studies
    # =========================================================================
    s13 = new_blank_slide(prs)
    add_chrome(
        s13, 13, "CASE STUDIES",
        "Fixing Quam's Aspect-Drift Failures While Preserving Rescues",
        "Query-anchored RRF recovers all three DL19 aspect-drift regressions and preserves or extends strong graph rescues.",
        tag_color=TEAL,
    )

    add_image_fit(s13, "aspect_drift_recovery.png", 0.85, 1.35, 11.60, 4.45)

    c_boxes = [
        ("1113437: Spruce Description", "QuAM dropped 0.24 → 0.12\nQCHE-v2 recovers: 0.2800", TEAL_LIGHT, TEAL),
        ("1112341: Thai Daily Life", "QuAM dropped 0.15 → 0.10\nQCHE-v2 recovers: 0.1765", TEAL_LIGHT, TEAL),
        ("47923: Axon Terminals Def.", "QuAM dropped 0.41 → 0.37\nQCHE-v2 recovers: 0.5122", TEAL_LIGHT, TEAL),
        ("Strong Rescues Intact", "833860 (Swiss food): 0.8571\n1037798 (Robert Gray): 1.000", CARD_BG, NAVY),
    ]
    for idx, (ch, ct, cbg, cbd) in enumerate(c_boxes):
        cx = 0.55 + idx * 3.10
        add_rect(s13, cx, 5.92, 2.93, 0.98, fill_rgb=cbg, border_rgb=cbd, border_pt=1.0, rounded=True)
        add_textbox(s13, cx + 0.10, 5.97, 2.73, 0.28, ch, font_size=11.5, bold=True, color=cbd)
        add_textbox(s13, cx + 0.10, 6.27, 2.73, 0.56, ct, font_size=11, color=CHARCOAL)

    # =========================================================================
    # SLIDE 14: Per-Query Delta, Correlations & Component B Diagnostics
    # =========================================================================
    s14 = new_blank_slide(prs)
    add_chrome(
        s14, 14, "DIAGNOSTICS",
        "Per-Query Wins, Error Correlations & Adaptive Budget Limits",
        "QCHE-v2 wins decisively on hard queries; rank disagreement avoids DL20 regression yet still trails fixed RRF.",
        tag_color=NAVY,
    )

    add_image_fit(s14, "v2_per_query_delta.png", 0.55, 1.36, 7.55, 2.80)
    add_image_fit(s14, "budget_signal_comparison.png", 0.55, 4.22, 7.55, 2.76)
    add_image_fit(s14, "query_feature_correlations.png", 8.28, 1.36, 4.50, 3.68)

    add_card(
        s14, 8.28, 5.14, 4.50, 1.84,
        "Diagnostic Takeaways",
        [
            ("Consistent Wins: ", "25W / 14T / 4L (DL19) and 23W / 22T / 9L (DL20)."),
            ("Targets Hard Queries: ", "QCHE gain correlates negatively with BM25 R@100 (r = -0.29) and QuAM gain (r = -0.24)."),
            ("Component B Negative Result: ", "Rank-disagree (0.6660) beats baseline on DL20 but trails fixed Full RRF (0.6982): 16 warm-up docs cannot forecast hops at t ≥ 3."),
        ],
        bg=CARD_BG, border=CARD_BORDER, header_color=NAVY, font_size=10.5, space_after=4,
    )

    # =========================================================================
    # SLIDE 15: Conclusion, Limitations, Future Work & Team Split
    # =========================================================================
    s15 = new_blank_slide(prs)
    add_chrome(
        s15, 15, "CONCLUSION",
        "Key Findings, Limitations, Future Directions & Team Ownership",
        "Reproducible corpus-graph retrieval benchmark with statistically verified gains and transparent limitations.",
        tag_color=TEAL,
    )

    add_card(
        s15, 0.55, 1.40, 3.92, 5.48,
        "Conclusions",
        [
            ("30-Run Verification: ", "Confirmed all published GAR/Quam trends on DL19 & DL20 on RTX 3050."),
            ("Root-Cause Audit: ", "Identified unanchored SetAff aspect drift as a core failure mode on 5/43 DL19 queries."),
            ("QCHE-v2 Gains: ", "RRF + exact BM25 + FP16 bge-small lifts R@100 by +4.45 pts on DL19 (p=0.0003) and +3.94 pts on held-out DL20 (p=0.0297)."),
            ("Near-Zero Cost: ", "+24.6 ms/q overhead on DL20; Fast64 runs faster than baseline (1615.5 ms/q)."),
        ],
        bg=TEAL_LIGHT, border=TEAL, header_color=TEAL, font_size=12, space_after=8,
    )

    add_card(
        s15, 4.71, 1.40, 3.92, 5.48,
        "Limitations & Future Work",
        [
            ("Current Boundaries: ", "133 MB dense encoder footprint + live lookup; scoped to c ∈ {50, 100} on MS MARCO; single-batch adaptive budget underperformed fixed RRF."),
            ("Hybrid Stage-1 Seeding: ", "Merge BM25 + TAS-B/BGE upfront to cure weak-seed traps (e.g., qid 1121709)."),
            ("Online Stopping Criteria: ", "Halt expansion when marginal RRF / MonoT5 gains saturate across odd hops."),
            ("Offline Pre-Encoding & Scale: ", "Store Int8/FP16 passage vectors offline; extend to c=1000, BEIR, and LLM rankers."),
        ],
        bg=CORAL_LIGHT, border=CORAL, header_color=CORAL, font_size=12, space_after=8,
    )

    add_card(
        s15, 8.87, 1.40, 3.91, 5.48,
        "Team Work Distribution",
        [
            ("Het Monpara (@het2518, 202511016): ", "Paper scope alignment, zero-leakage tuning protocol (DL19 → frozen DL20), statistical significance validation (t-test & Wilcoxon), visual diagnostics, and IEEE paper/deck design."),
            ("Kunj Shah (@Kunjshah06, 202511031): ", "Windows PyTerrier compatibility layer, 30-run baseline execution across c ∈ {50,100,1000}, DL19 failure analysis, and QCHE v1/v2 engineering (RRF, FP16, Prefilter-K, unit tests)."),
            ("Deliverables: ", "GitHub repo + unit tests + 10-page IEEE PDF report + 15-slide presentation."),
        ],
        bg=CARD_BG, border=NAVY, header_color=NAVY, font_size=12, space_after=8,
    )

    os.makedirs(os.path.dirname(OUT_PPTX), exist_ok=True)
    prs.save(OUT_PPTX)
    print(f"Saved {len(prs.slides)}-slide widescreen presentation -> {OUT_PPTX}")


if __name__ == "__main__":
    build_deck()
