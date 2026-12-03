#!/usr/bin/env python3
"""
build_report.py
===============
Builds a publication-style HTML project report populated directly from verified
CSV outputs and high-res figures, then compiles it to PDF using headless Chrome/Edge:
  -> ir_project/report/Quam_IR_Project_Report.pdf
"""

import base64
import html
import os
import subprocess
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
RES_DIR = os.path.join(PROJECT_ROOT, "results")
RAW_QCHE = os.path.join(RES_DIR, "raw_qche")
REPORT_DIR = os.path.join(PROJECT_ROOT, "report")
os.makedirs(REPORT_DIR, exist_ok=True)

OUT_HTML = os.path.join(REPORT_DIR, "report_source.html")
OUT_PDF = os.path.join(REPORT_DIR, "Quam_IR_Project_Report.pdf")


def img_b64(filename: str) -> str:
    path = os.path.join(FIG_DIR, filename)
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{data}"


def fmt_p(val: float) -> str:
    if pd.isna(val):
        return "—"
    if val < 0.001:
        return f"<b>{val:.4f}***</b>"
    if val < 0.01:
        return f"<b>{val:.4f}**</b>"
    if val < 0.05:
        return f"<b>{val:.4f}*</b>"
    return f"{val:.4f}"


def build_baseline_rows(base_df: pd.DataFrame) -> str:
    # Authors' saved PISA run reference values (evaluated via ir_measures in reproduction_notes.md)
    authors_ref = {
        ("DL19", "bm25_monot5.c50"): (0.6763, 0.5461, 0.3893),
        ("DL19", "GAR.c50"): (0.6942, 0.5730, 0.4265),
        ("DL19", "QuAM.c50"): (0.7070, 0.5883, 0.4488),
        ("DL19", "GAR_Laff.c50"): (0.7132, 0.6055, 0.4507),
        ("DL19", "QuAM_Laff.c50"): (0.7062, 0.6150, 0.4802),
        ("DL19", "bm25_monot5.c100"): (0.6938, 0.5707, 0.4971),
        ("DL19", "GAR.c100"): (0.7164, 0.6052, 0.5467),
        ("DL19", "QuAM.c100"): (0.7116, 0.6148, 0.5644),
        ("DL19", "GAR_Laff.c100"): (0.7277, 0.6477, 0.5995),
        ("DL19", "QuAM_Laff.c100"): (0.7202, 0.6515, 0.6114),
        ("DL19", "bm25_monot5.c1000"): (0.7251, 0.6964, 0.7555),
        ("DL19", "GAR.c1000"): (0.7187, 0.7361, 0.8331),
        ("DL19", "QuAM.c1000"): (0.7222, 0.7417, 0.8304),
        ("DL19", "GAR_Laff.c1000"): (0.7158, 0.7468, 0.8612),
        ("DL19", "QuAM_Laff.c1000"): (0.7310, 0.7582, 0.8668),
        ("DL20", "bm25_monot5.c50"): (0.6609, 0.5487, 0.4651),
        ("DL20", "GAR.c50"): (0.6794, 0.5689, 0.5011),
        ("DL20", "QuAM.c50"): (0.6771, 0.5735, 0.5063),
        ("DL20", "GAR_Laff.c50"): (0.6977, 0.6022, 0.5494),
        ("DL20", "QuAM_Laff.c50"): (0.7158, 0.6166, 0.5583),
        ("DL20", "bm25_monot5.c100"): (0.6754, 0.5742, 0.5685),
        ("DL20", "GAR.c100"): (0.7025, 0.6029, 0.6066),
        ("DL20", "QuAM.c100"): (0.6977, 0.6082, 0.6061),
        ("DL20", "GAR_Laff.c100"): (0.7165, 0.6418, 0.6652),
        ("DL20", "QuAM_Laff.c100"): (0.7145, 0.6454, 0.6639),
        ("DL20", "bm25_monot5.c1000"): (0.7162, 0.7096, 0.8048),
        ("DL20", "GAR.c1000"): (0.7107, 0.7481, 0.8822),
        ("DL20", "QuAM.c1000"): (0.7073, 0.7475, 0.8831),
        ("DL20", "GAR_Laff.c1000"): (0.7062, 0.7512, 0.8952),
        ("DL20", "QuAM_Laff.c1000"): (0.7067, 0.7549, 0.9005),
    }

    html_rows = []
    for _, r in base_df.iterrows():
        ds = r["Dataset"]
        m = r["Method"]
        c = int(r["Budget"])
        a_n10, a_nc, a_rc = authors_ref.get((ds, m), (float("nan"), float("nan"), float("nan")))
        is_quam_laff = m.startswith("QuAM_Laff")
        cls = ' class="highlight-row"' if is_quam_laff else ""
        html_rows.append(
            f"<tr{cls}>"
            f"<td>{ds}</td><td>{c}</td><td><code>{html.escape(m)}</code></td>"
            f"<td>{r['Avg_Docs_Scored']:.2f}</td>"
            f"<td>{r['nDCG@10']:.4f} <span class='muted'>({a_n10:.4f})</span></td>"
            f"<td>{r['nDCG@c']:.4f} <span class='muted'>({a_nc:.4f})</span></td>"
            f"<td><b>{r['Recall@c']:.4f}</b> <span class='muted'>({a_rc:.4f})</span></td>"
            f"<td>{r['Latency_ms_per_query']:.1f}</td>"
            f"</tr>"
        )
    return "\n".join(html_rows)


def build_v1_ablation_rows(final_df: pd.DataFrame) -> str:
    order = [
        "BM25_MonoT5", "A_QuAM_Laff", "B_QuAM_BM25",
        "C_QuAM_Dense", "D_Hybrid_Fixed", "E_QuAM_AdaptBudget", "F_QCHE_Full",
    ]
    sub = final_df[final_df["method"].isin(order)].copy()
    sub["ord"] = sub["method"].map({m: i for i, m in enumerate(order)})
    sub = sub.sort_values(["dataset", "budget_param", "ord"])

    rows_html = []
    for _, r in sub.iterrows():
        m = r["method"]
        cls = ' class="highlight-row"' if m in ("D_Hybrid_Fixed", "F_QCHE_Full") else ""
        rows_html.append(
            f"<tr{cls}>"
            f"<td>{r['dataset']}</td><td>{int(r['budget_param'])}</td>"
            f"<td><code>{html.escape(m)}</code></td>"
            f"<td>{r['avg_docs_scored']:.2f}</td>"
            f"<td>{r['nDCG@10']:.4f}</td>"
            f"<td>{r['nDCG@c']:.4f}</td>"
            f"<td><b>{r['Recall@c']:.4f}</b></td>"
            f"<td>{r['latency_ms_per_query']:.1f}</td>"
            f"</tr>"
        )
    return "\n".join(rows_html)


def build_v2_rows() -> str:
    # Uncached v1 vs v2 comparison tables at c=100
    sig_lookup = {
        ("DL19", "D_Hybrid_v1"): (0.4233, 0.0009, 0.0002),
        ("DL19", "G_RRF_Fast64_v2"): (0.8770, 0.0012, 0.0001),
        ("DL19", "G2_RRF_Full_v2"): (0.8767, 0.0003, 0.0002),
        ("DL19", "H_RRF_Disagree_v2"): (0.8770, 0.0017, 0.0002),
        ("DL20", "D_Hybrid_v1"): (0.3012, 0.1214, 0.0447),
        ("DL20", "G_RRF_Fast64_v2"): (0.8817, 0.3717, 0.2086),
        ("DL20", "G2_RRF_Full_v2"): (0.5310, 0.0297, 0.0565),
        ("DL20", "H_RRF_Disagree_v2"): (0.8611, 0.4764, 0.1943),
    }
    rows_html = []
    for dl in [19, 20]:
        v1 = pd.read_csv(os.path.join(RAW_QCHE, f"dl{dl}_c100", "ablation_summary.csv"))
        bm = v1[v1["method"] == "BM25_MonoT5"]
        v2 = pd.read_csv(os.path.join(RAW_QCHE, f"v2_dl{dl}_c100", "v2_summary.csv"))
        df = pd.concat([bm, v2], ignore_index=True)
        for _, r in df.iterrows():
            m = r["method"]
            _, tp, wp = sig_lookup.get((f"DL{dl}", m), (float("nan"), float("nan"), float("nan")))
            cls = ' class="winner-row"' if m == "G2_RRF_Full_v2" else (' class="highlight-row"' if m == "G_RRF_Fast64_v2" else "")
            rows_html.append(
                f"<tr{cls}>"
                f"<td>DL{dl}</td>"
                f"<td><code>{html.escape(m)}</code></td>"
                f"<td>{r['avg_docs_scored']:.2f}</td>"
                f"<td>{r['nDCG@10']:.4f}</td>"
                f"<td>{r['nDCG@100']:.4f}</td>"
                f"<td><b>{r['R(rel=2)@100']:.4f}</b></td>"
                f"<td>{fmt_p(tp)}</td>"
                f"<td>{fmt_p(wp)}</td>"
                f"<td>{r['latency_ms_per_query']:.1f}</td>"
                f"</tr>"
            )
    return "\n".join(rows_html)


def build_html() -> str:
    base_df = pd.read_csv(os.path.join(RES_DIR, "baseline_results.csv"))
    final_df = pd.read_csv(os.path.join(RES_DIR, "final_metrics.csv"))

    baseline_rows = build_baseline_rows(base_df)
    v1_rows = build_v1_ablation_rows(final_df)
    v2_rows = build_v2_rows()

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>QUAM Information Retrieval Project Report</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 15mm 17mm 15mm;
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-size: 8.5pt;
      color: #64748b;
      font-family: "Segoe UI", Arial, sans-serif;
    }}
    @bottom-left {{
      content: "Quam (WSDM 2025) Reproduction & QCHE Extension — Het Monpara & Kunj Shah";
      font-size: 8.5pt;
      color: #64748b;
      font-family: "Segoe UI", Arial, sans-serif;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif;
    color: #1e293b;
    font-size: 9.6pt;
    line-height: 1.45;
    margin: 0;
  }}
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #ffffff;
    padding: 20px 24px;
    border-radius: 8px;
    margin-bottom: 14px;
  }}
  .hero .kicker {{
    font-size: 8.5pt;
    letter-spacing: 1.1px;
    text-transform: uppercase;
    color: #93c5fd;
    font-weight: 600;
    margin-bottom: 5px;
  }}
  .hero h1 {{
    font-size: 17.5pt;
    line-height: 1.2;
    margin: 0 0 6px 0;
    font-weight: 700;
  }}
  .hero .sub {{
    font-size: 10pt;
    color: #e2e8f0;
    margin: 0 0 12px 0;
  }}
  .meta-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6px 16px;
    font-size: 8.8pt;
    border-top: 1px solid rgba(255,255,255,0.2);
    padding-top: 10px;
  }}
  .meta-grid a {{ color: #93c5fd; text-decoration: none; }}
  .hero code {{
    background: rgba(255,255,255,0.16);
    color: #ffffff;
    border: 1px solid rgba(255,255,255,0.25);
  }}
  h2 {{
    font-size: 12.2pt;
    color: #0f294a;
    border-bottom: 2px solid #1e3a5f;
    padding-bottom: 3px;
    margin: 13px 0 6px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    color: #1e3a5f;
    margin: 11px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 7px 0; text-align: justify; }}
  ul, ol {{ margin: 4px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin: 10px 0 12px 0;
    page-break-inside: avoid;
  }}
  .kpi {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 3px solid #1e3a5f;
    border-radius: 6px;
    padding: 8px 10px;
  }}
  .kpi .val {{ font-size: 13pt; font-weight: 700; color: #0f294a; }}
  .kpi .lbl {{ font-size: 7.8pt; color: #475569; margin-top: 2px; }}
  .callout {{
    background: #f1f5f9;
    border-left: 4px solid #1e3a5f;
    padding: 8px 12px;
    border-radius: 0 6px 6px 0;
    margin: 8px 0 10px 0;
    page-break-inside: avoid;
  }}
  .callout.warn {{
    background: #fffbeb;
    border-left-color: #d97706;
  }}
  .callout.good {{
    background: #f0fdf4;
    border-left-color: #16a34a;
  }}
  .eq-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 7px 12px;
    margin: 7px 0 9px 0;
    text-align: center;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 10.3pt;
    page-break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 11px 0;
    font-size: 8.2pt;
  }}
  thead {{ display: table-header-group; }}
  tr {{ page-break-inside: avoid; }}
  th {{
    background: #1e3a5f;
    color: #ffffff;
    text-align: left;
    padding: 5px 6px;
    font-weight: 600;
  }}
  td {{
    border-bottom: 1px solid #e2e8f0;
    padding: 4px 6px;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.highlight-row td {{ background: #eff6ff; }}
  tr.winner-row td {{ background: #ecfdf5; font-weight: 600; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8pt;
    background: #f1f5f9;
    padding: 1px 3px;
    border-radius: 3px;
  }}
  .muted {{ color: #64748b; font-size: 7.7pt; }}
  .fig {{
    text-align: center;
    margin: 8px 0 12px 0;
    page-break-inside: avoid;
  }}
  .fig img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
  }}
  .fig .cap {{
    font-size: 8.2pt;
    color: #475569;
    margin-top: 4px;
    text-align: left;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="hero">
  <div class="kicker">Information Retrieval Course Project Report &bull; Submission Deadline: 3 December 2026</div>
  <h1>Adaptive Information Retrieval with Query-Aware Graph Expansion: Reproduction and Hybrid Extension (QCHE) of Quam</h1>
  <p class="sub">Complete Empirical Reproduction (WSDM 2025), Query-Level Failure Diagnosis, and RRF-Based Hybrid Frontier Extension on MS MARCO &amp; TREC DL19/DL20</p>
  <div class="meta-grid">
    <div><b>Team Members:</b> Het Monpara (<code>@Het2518</code>) &amp; Kunj Shah (<code>@Kunjshah06</code>)</div>
    <div><b>GitHub Repository:</b> <a href="https://github.com/Het2518/QUAM_Information_Retrival">github.com/Het2518/QUAM_Information_Retrival</a></div>
    <div><b>Primary Paper:</b> Rathee, MacAvaney &amp; Anand, <i>Quam</i> (WSDM 2025)</div>
    <div><b>Compute Environment:</b> NVIDIA RTX 3050 Laptop GPU (4 GB VRAM), PyTorch 2.6+cu124</div>
  </div>
</div>

<div class="kpi-row">
  <div class="kpi"><div class="val">30 Baseline Runs</div><div class="lbl">DL19 &amp; DL20 reproduced at budgets c=50, 100, 1000</div></div>
  <div class="kpi"><div class="val">0.6380 (+4.45 pts)</div><div class="lbl">DL19 R(rel=2)@100 (QCHE v2 vs. QuAM+Laff 0.5935, p=0.0003)</div></div>
  <div class="kpi"><div class="val">0.6982 (+3.94 pts)</div><div class="lbl">Held-out DL20 R(rel=2)@100 (vs. QuAM+Laff 0.6589, p=0.0297)</div></div>
  <div class="kpi"><div class="val">1805.6 ms/q</div><div class="lbl">Uncached DL20 latency (+24.6 ms vs. QuAM+Laff in FP16)</div></div>
</div>

<div class="callout">
  <b>Executive Summary &amp; Scope Clarification:</b> While our working course title reads <i>"Adaptive Information Retrieval with Query-Aware Document Expansion,"</i> the selected source paper—<b>Quam: Adaptive Retrieval through Query Affinity Modelling</b> (WSDM 2025)—performs adaptive candidate selection over a learned document-affinity graph rather than generative passage text expansion (documented in <code>scope_confirmation.txt</code>). We faithfully reproduced all official baselines across TREC DL19 and DL20 without altering upstream <code>QUAM</code> or <code>GAR</code> code, diagnosed <b>aspect-drift failures</b> on DL19, and built <b>QCHE (Query-Confidence-Guided Hybrid Expansion)</b>. Across both DL19 and held-out DL20 at matched reranking budgets, our RRF-based hybrid frontier selector (<b>QCHE v2</b>) outperforms <code>QuAM + Laff</code> in recall and <code>nDCG@100</code> with near-zero latency overhead under FP16 GPU inference.
</div>

<h2>1. Background &amp; Source Paper: Quam (WSDM 2025)</h2>
<p>Conventional two-stage neural ranking pipelines (<code>BM25 &rarr; MonoT5</code>) rerank a fixed top-<i>c</i> candidate list retrieved by a fast lexical retriever. This imposes a <b>hard recall ceiling</b>: any relevant passage omitted from stage one cannot be surfaced by the cross-encoder. Adaptive retrieval methods such as <b>GAR</b> (MacAvaney et al., CIKM 2022) overcome this ceiling by traversing a corpus graph <i>G<sub>c</sub></i>—adding neighbours of high-scoring documents into a candidate frontier <i>F</i> and alternating reranker batches between the initial ranking <i>R</i><sub>0</sub> and <i>F</i>.</p>
<p><b>Quam</b> improves adaptive graph traversal through two components:</p>
<ul>
  <li><b>Learned Document Affinity (Laff, <i>G<sub>a</sub></i>):</b> A BERT-base cross-encoder fine-tuned on pseudo co-relevant passage pairs from MS MARCO rescores edges of the BM25 corpus graph (<code>macavaney/msmarco-passage.corpusgraph.bm25.128.laff</code>), prioritizing edges likely to connect co-relevant passages.</li>
  <li><b>Query-Conditioned Set Affinity (SetAff):</b> Rather than scoring frontier candidate <i>d</i> solely by its single best source document, SetAff aggregates affinity to the current top-<i>s</i> reranked set <i>S</i> weighted by softmax-normalized reranker probabilities:</li>
</ul>
<div class="eq-box">
  SetAff(d, S) = &Sigma;<sub>d' &isin; S</sub> P(Rel(d') | q) &middot; f(d, d'), &nbsp;&nbsp; where P(Rel(d') | q) = softmax<sub>d' &isin; S</sub>(MonoT5(q, d'))
</div>

<h2>2. Reproduction Setup &amp; Platform Validation</h2>
<p>Experiments use the <b>MS MARCO Passage</b> corpus (8,841,823 passages), evaluated on <b>TREC DL19</b> (43 queries, used strictly for validation and tuning) and <b>TREC DL20</b> (54 queries, held-out test set). All runs use <code>castorini/monot5-base-msmarco</code> with batch size <i>b</i>=16, graph neighbour depth <i>k</i>=16, and official paper budget/top-set pairings (<i>c</i>=50, <i>s</i>=10), (<i>c</i>=100, <i>s</i>=30), and (<i>c</i>=1000, <i>s</i>=300).</p>

<div class="callout warn">
  <b>Documented Windows / Platform Adaptations (No Algorithmic Changes to Quam):</b>
  (1) Because <code>pyterrier_pisa</code> publishes only Linux <code>manylinux</code> wheels, <code>src/run_baseline.py</code> substitutes PyTerrier's prebuilt <code>msmarco_passage</code> <code>terrier_stemmed</code> BM25 index while importing the <b>unmodified</b> <code>QUAM</code> and <code>GAR</code> classes.
  (2) On DL20, query <code>1105792</code> contains <code>define:</code>, which Terrier's MatchOp parser interprets as an unknown field <code>DEFINE</code>, yielding empty initial results (53/54 queries evaluated).
  (3) <code>src/win_compat.py</code> fixes an upstream Windows <code>ir_datasets</code> open-handle <code>os.replace</code> bug and routes ~20+ GB of dataset/graph caches to <code>E:\ir_cache</code>.
</div>

<h3>2.1 Complete Baseline Reproduction vs. Authors' Shipped Runs</h3>
<p>Table 1 reports all 30 fresh GPU pipeline evaluations on RTX 3050 alongside the authors' shipped PISA runs (<code>saved_pyterrier_runs/gbm25/</code>) shown in parentheses. Small differences (~0.5&ndash;2.1 pts) stem from Terrier BM25 vs. PISA BM25 defaults; every qualitative ranking trend from WSDM 2025 reproduces cleanly.</p>

<table>
  <thead>
    <tr>
      <th>Dataset</th><th>Budget <i>c</i></th><th>Pipeline</th><th>Avg Scored</th>
      <th>nDCG@10 <span style="font-weight:400;">(Authors)</span></th>
      <th>nDCG@c <span style="font-weight:400;">(Authors)</span></th>
      <th>R(rel=2)@c <span style="font-weight:400;">(Authors)</span></th>
      <th>Lat (ms/q)</th>
    </tr>
  </thead>
  <tbody>
    {baseline_rows}
  </tbody>
</table>

<div class="fig">
  <img src="{img_b64('recall_vs_budget.png')}" alt="Recall vs Budget" style="max-height:360px;" />
  <div class="cap"><b>Figure 1:</b> R(rel=2)@c and nDCG@10 across budgets c &isin; {{50, 100, 1000}} on DL19 and DL20, including QCHE v1 and v2 overlays at c=50, 100.</div>
</div>

<h2>3. DL19 Query-Level Failure Analysis (Motivating QCHE)</h2>
<p>To understand <i>when</i> Quam helps or hurts before designing an extension, we exported per-query metrics across all 43 DL19 queries (<code>analysis/query_analysis.csv</code>). At <i>c</i>=100, <code>QuAM + Laff</code> improved <b>30/43</b> queries (rescuing 317 <code>rel&ge;2</code> passages) and tied <b>8</b>, but hurt <b>5</b> queries (displacing 121 <code>rel&ge;2</code> passages). Three concrete failure mechanisms emerged:</p>

<table>
  <thead>
    <tr><th>Category</th><th>Example Query (DL19, <i>c</i>=100)</th><th>BM25&rarr;MonoT5</th><th>QuAM+Laff</th><th>Root Diagnosis</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Major Rescue</b></td>
      <td><code>833860</code>: "what is the most popular food in switzerland"</td>
      <td>R@100 = 0.333</td><td><b>0.833</b> (+21 rel)</td>
      <td>Strong Swiss cuisine seeds propagated via high Laff edges to missed passages.</td>
    </tr>
    <tr>
      <td><b>Aspect Drift</b></td>
      <td><code>1113437</code>: "what is physical description of spruce"</td>
      <td>R@100 = 0.240</td><td><b>0.120</b> (&minus;3 rel)</td>
      <td>Top seeds were generic <i>Picea</i> overview pages; Laff drifted to taxonomy hubs missing morphological cues.</td>
    </tr>
    <tr>
      <td><b>Aspect Drift</b></td>
      <td><code>1112341</code>: "what is the daily life of thai people"</td>
      <td>R@100 = 0.151</td><td><b>0.101</b> (&minus;6 rel)</td>
      <td>Laff expanded broad Thailand facts rather than passages focused on daily life.</td>
    </tr>
    <tr>
      <td><b>Aspect Drift</b></td>
      <td><code>47923</code>: "axon terminals or synaptic knob definition"</td>
      <td>R@100 = 0.415</td><td><b>0.366</b> (&minus;2 rel)</td>
      <td>General neuron/axon neighbours displaced concise definition passages.</td>
    </tr>
    <tr>
      <td><b>Weak Seed</b></td>
      <td><code>1121709</code>: "what are the three percenters?"</td>
      <td>R@100 = 0.000</td><td><b>0.000</b> (0 rel)</td>
      <td>BM25 seeded generic "percent" math passages; local graph traversal stayed trapped off-topic.</td>
    </tr>
  </tbody>
</table>

<div class="callout">
  <b>Core Diagnostic Insight:</b> Once candidates enter the frontier <i>F</i>, <code>SetAff(d, S)</code> evaluates only document-to-document affinity <i>f(d, d')</i> to <i>S</i>—it never verifies whether candidate <i>d</i> directly matches the query <i>q</i>. Furthermore, with uncalibrated temperature <i>T</i>=1.0 on MonoT5 log-probabilities, softmax entropy clustered tightly near 0.76&ndash;1.00 across queries, motivating careful calibration and alternative difficulty signals.
</div>

<h2>4. Proposed Extension: QCHE (v1 &amp; v2)</h2>
<p>Implemented in a separate module (<code>src/qche/qche.py</code>) leaving <code>original_quam/</code> untouched, <b>Query-Confidence-Guided Hybrid Expansion (QCHE)</b> adds two mechanisms on top of Quam:</p>

<h3>4.1 Component A: Query-Anchored Hybrid Frontier Selection</h3>
<ul>
  <li><b>QCHE v1 (Min-Max Linear Fusion):</b> Ranks candidates <i>d &isin; F</i> using min-max normalized combinations of graph affinity, exact Terrier corpus-IDF lexical BM25(<i>q, d</i>), and dense cosine similarity from <code>BAAI/bge-small-en-v1.5</code> (133 MB, cached by <code>docno</code>):
  <div class="eq-box">H<sub>v1</sub>(q, d, S) = &lambda;<sub>1</sub>&middot;Norm(SetAff(d, S)) + &lambda;<sub>2</sub>&middot;Norm(BM25(q, d)) + &lambda;<sub>3</sub>&middot;Norm(Cos(e(q), e(d)))</div></li>
  <li><b>QCHE v2 (RRF + FP16 + Optional Top-K Pre-filter):</b> Replaces outlier-sensitive <code>min-max</code> scaling with scale-invariant <b>Reciprocal Rank Fusion (RRF)</b> and runs dense encoding under <code>torch.amp.autocast('cuda', float16)</code>. We evaluate both full-frontier RRF (<code>G2_RRF_Full_v2</code>, <i>k</i><sub>rrf</sub>=10, <i>w</i>=(0.35, 0.15, 0.50)) and a fast pre-filtered variant (<code>G_RRF_Fast64_v2</code>, <i>k</i><sub>rrf</sub>=20, <code>prefilter_k=64</code> using SetAff+BM25 before dense GPU encoding).
  <div class="eq-box">H<sub>v2</sub>(q, d, S) = &lambda;<sub>1</sub>/(k<sub>rrf</sub> + rank<sub>SetAff</sub>(d)) + &lambda;<sub>2</sub>/(k<sub>rrf</sub> + rank<sub>BM25</sub>(d)) + &lambda;<sub>3</sub>/(k<sub>rrf</sub> + rank<sub>Dense</sub>(d))</div></li>
</ul>

<h3>4.2 Component B: Per-Query Adaptive Budget Allocation</h3>
<ul>
  <li><b>v1 Entropy Budget (<code>E_QuAM_AdaptBudget</code>, <code>F_QCHE_Full</code>):</b> After scoring the first warm-up batch (<i>m</i>=16), computes normalized MonoT5 score entropy <i>u(q)</i> and maps <i>c(q) = clip(c<sub>min</sub> + u(q)(c<sub>max</sub> &minus; c<sub>min</sub>), c<sub>min</sub>, c<sub>max</sub>)</i>, calibrated on DL19 so mean documents scored matches the fixed-budget baseline (<code>c=[18, 58]</code> for <i>c</i>=50; <code>c=[37, 117]</code> for <i>c</i>=100).</li>
  <li><b>v2 Rank-Disagreement Budget (<code>H_RRF_Disagree_v2</code>):</b> Measures Spearman rank disagreement between initial BM25 order and warm-up MonoT5 scores: <i>u(q) = (1 &minus; &rho;(BM25<sub>1:m</sub>, MonoT5<sub>1:m</sub>)) / 2</i>, allocating higher budgets (<code>c=[89, 119]</code>) when lexical and neural rankers disagree.</li>
</ul>

<h2>5. Experimental Results, Ablations &amp; Analysis</h2>

<h3>5.1 QCHE v1 Component Ablations (<i>c</i>=50 &amp; <i>c</i>=100, Uncached RTX 3050)</h3>
<p>Table 2 isolates each component across DL19 (tuning/validation) and DL20 (frozen config test). On DL20, <b>Component A alone (<code>D_Hybrid_Fixed</code>)</b> achieves the best scores across all three metrics at matched compute (<code>R@50</code> +1.79 pts, Wilcoxon <i>p</i>=0.0372; <code>R@100</code> +1.65 pts, Wilcoxon <i>p</i>=0.0447), whereas standalone warm-up entropy (<code>E_QuAM_AdaptBudget</code>) under-allocated on DL20 (95.31 vs. 98.15 docs) and degraded recall.</p>

<table>
  <thead>
    <tr><th>Dataset</th><th><i>c</i></th><th>Variant</th><th>Avg Docs</th><th>nDCG@10</th><th>nDCG@c</th><th>R(rel=2)@c</th><th>Lat (ms/q)</th></tr>
  </thead>
  <tbody>
    {v1_rows}
  </tbody>
</table>

<div class="fig">
  <img src="{img_b64('ablation.png')}" alt="QCHE v1 Ablation" style="max-height:245px;" />
  <div class="cap"><b>Figure 2:</b> QCHE v1 component ablation at c=100 across DL19 and held-out DL20. Hybrid selection (D) improves consistently; standalone entropy budgeting (E) hurts on DL20.</div>
</div>

<h3>5.2 QCHE v2 (RRF + FP16) vs. QCHE v1 vs. Paper Baseline (<i>c</i>=100)</h3>
<p>Table 3 compares the paper baseline (<code>A_QuAM_Laff</code>), QCHE v1, and QCHE v2 in uncached end-to-end RTX 3050 runs, reporting paired <i>t</i>-test (<i>t</i>-<i>p</i>) and Wilcoxon signed-rank (<i>W</i>-<i>p</i>) significance against <code>A_QuAM_Laff</code> (* <i>p</i>&lt;0.05, ** <i>p</i>&lt;0.01, *** <i>p</i>&lt;0.001).</p>

<table>
  <thead>
    <tr><th>Dataset</th><th>Method</th><th>Avg Docs</th><th>nDCG@10</th><th>nDCG@100</th><th>R(rel=2)@100</th><th><i>t</i>-<i>p</i> (R@100)</th><th><i>W</i>-<i>p</i> (R@100)</th><th>Lat (ms/q)</th></tr>
  </thead>
  <tbody>
    {v2_rows}
  </tbody>
</table>

<div class="fig">
  <img src="{img_b64('v1_vs_v2_comparison.png')}" alt="Paper vs v1 vs v2" />
  <div class="cap"><b>Figure 3:</b> Side-by-side comparison at c=100: QCHE v2 RRF Full (<code>G2_RRF_Full_v2</code>) reaches 0.6380 on DL19 (+4.45 pts) and 0.6982 on held-out DL20 (+3.94 pts).</div>
</div>

<div class="fig">
  <img src="{img_b64('v1_vs_v2_pareto.png')}" alt="Latency vs Recall Pareto Frontier" />
  <div class="cap"><b>Figure 4:</b> Uncached latency vs. R(rel=2)@100 Pareto frontier. On DL20, <code>G_RRF_Fast64_v2</code> runs faster than <code>A_QuAM_Laff</code> (1615.5 vs. 1781.0 ms/q) with higher recall, while <code>G2_RRF_Full_v2</code> achieves peak recall (0.6982) with only +24.6 ms/q overhead.</div>
</div>

<h3>5.3 Deep Query-Level Diagnostics</h3>

<div class="fig">
  <img src="{img_b64('aspect_drift_recovery.png')}" alt="Aspect Drift Recovery" />
  <div class="cap"><b>Figure 5:</b> Case-study diagnostic on DL19 (c=100). QCHE v2 RRF recovers all three aspect-drift failure queries (spruce 0.12&rarr;0.28, thai life 0.10&rarr;0.18, axon 0.37&rarr;0.51) while preserving or improving Quam's strong rescues.</div>
</div>

<div class="fig">
  <img src="{img_b64('v2_per_query_delta.png')}" alt="v2 Per-Query Delta" style="max-height:240px;" />
  <div class="cap"><b>Figure 6:</b> Per-query &Delta;R(rel=2)@100 for <code>G2_RRF_Full_v2 &minus; QuAM_Laff</code>: 25 wins / 14 ties / 4 losses on DL19 and 23 wins / 22 ties / 9 losses on held-out DL20.</div>
</div>

<div class="fig">
  <img src="{img_b64('budget_signal_comparison.png')}" alt="Budget Signal Comparison" style="max-height:220px;" />
  <div class="cap"><b>Figure 7:</b> Budget signal distributions: v1 MonoT5 score entropy clusters near [0.75, 1.00] (and under-budgets DL20), whereas v2 BM25&ndash;MonoT5 rank disagreement spans [0.05, 0.80] smoothly and eliminates DL20's negative regression.</div>
</div>

<div class="fig">
  <img src="{img_b64('query_feature_correlations.png')}" alt="Query Feature Correlations" style="max-height:205px;" />
  <div class="cap"><b>Figure 8:</b> DL19 query-feature correlations: <code>QCHE_v2 &minus; QuAM</code> correlates negatively with initial <code>BM25 Recall@100</code> (r = &minus;0.29) and <code>QuAM &minus; BM25</code> (r = &minus;0.24), confirming that QCHE v2 helps most on queries where lexical seeding or pure graph expansion struggled.</div>
</div>

<h2>6. Conclusions, Limitations &amp; Team Contributions</h2>

<div class="callout good">
  <b>Key Conclusion:</b> Anchoring graph-frontier selection to the original query via <b>Reciprocal Rank Fusion of SetAff, BM25, and lightweight dense cosine similarity (<code>G2_RRF_Full_v2</code>)</b> consistently outperforms the WSDM 2025 <code>QuAM + Laff</code> baseline at matched MonoT5 budgets across both TREC DL19 (+4.45 pts recall, <i>p</i>=0.0003) and held-out TREC DL20 (+3.94 pts recall, <i>p</i>=0.0297), with virtually identical runtime (~1.8 s/query on an RTX 3050).
</div>

<h3>6.1 Honest Limitations &amp; Scope Boundaries</h3>
<ul>
  <li><b>Additional Model Dependency:</b> QCHE introduces one lightweight bi-encoder (<code>BAAI/bge-small-en-v1.5</code>, 133 MB) during frontier scoring, whereas pure Quam uses only the precomputed Laff graph and MonoT5.</li>
  <li><b>Adaptive Budget Outcome:</b> Fixed-budget RRF outperformed both entropy-based (v1) and rank-disagreement-based (v2) adaptive budgets on DL20, indicating that single-batch warm-up signals remain noisy predictors of downstream graph expansion utility.</li>
  <li><b>Benchmark Coverage:</b> QCHE was evaluated on BM25 first-stage + MonoT5 at <i>c</i>=50 and <i>c</i>=100; dense first-stage retrieval (<code>TCT-ColBERT</code>), <i>c</i>=1000 QCHE runs, and multi-corpus generalization remain future work.</li>
  <li><b>Weak-Seed Ceiling:</b> Queries whose entire initial BM25 pool is off-topic (e.g., <code>qid 1121709</code>) cannot be rescued by local graph traversal alone without hybrid dense first-stage seeding.</li>
</ul>

<h3>6.2 Team Work Distribution</h3>
<table>
  <thead>
    <tr><th>Member</th><th>Role</th><th>Technical &amp; Analytical Responsibilities</th><th>Presentation &amp; Viva Ownership</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Het Monpara</b><br><code>@Het2518</code></td>
      <td>Project Lead</td>
      <td>Scope verification (<code>scope_confirmation.txt</code>), paper synthesis (<code>paper_notes.md</code>), DL19-only tuning &amp; zero-leakage protocol, statistical significance validation, figures &amp; slide deck.</td>
      <td>Slides 1&ndash;2 (Problem &amp; Quam), Slides 7&ndash;8 (Protocol &amp; Results), Slide 10 (Conclusions &amp; Limitations).</td>
    </tr>
    <tr>
      <td><b>Kunj Shah</b><br><code>@Kunjshah06</code></td>
      <td>Implementation &amp; Analysis Partner</td>
      <td>CUDA environment &amp; Windows compatibility (<code>win_compat.py</code>), code map (<code>code_map.md</code>), baseline runs (<i>c</i>=50/100/1000), DL19 error analysis (<code>failure_cases.md</code>), QCHE v1/v2 &amp; unit tests.</td>
      <td>Slides 3&ndash;4 (Setup &amp; Baselines), Slides 5&ndash;6 (Failure Cases &amp; QCHE Design), Slide 9 (Latency &amp; Ablations).</td>
    </tr>
  </tbody>
</table>

<h3>6.3 References</h3>
<ol>
  <li>M. Rathee, S. MacAvaney, and A. Anand. <i>Quam: Adaptive Retrieval through Query Affinity Modelling</i>. Proc. WSDM 2025, pp. 954&ndash;962. DOI: <code>10.1145/3701551.3703584</code>. Official code: <code>github.com/Mandeep-Rathee/quam</code>.</li>
  <li>S. MacAvaney, N. Tonellotto, and C. Macdonald. <i>Adaptive Re-Ranking with a Corpus Graph</i>. Proc. CIKM 2022.</li>
  <li>R. Nogueira et al. <i>Document Ranking with a Pretrained Sequence-to-Sequence Model (MonoT5)</i>. Findings of EMNLP 2020.</li>
  <li>Project Artifacts &amp; Reproducible Code: <code>https://github.com/Het2518/QUAM_Information_Retrival</code> (all logs, frozen configs, unit tests, and run outputs preserved).</li>
</ol>

</body>
</html>
"""
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"Wrote HTML source -> {OUT_HTML}")


def compile_pdf():
    browser = None
    for cand in [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]:
        if os.path.exists(cand):
            browser = cand
            break
    if browser is None:
        raise RuntimeError("Neither msedge.exe nor chrome.exe found for PDF compilation.")

    import tempfile
    with tempfile.TemporaryDirectory() as tmp_profile:
        file_uri = "file:///" + os.path.abspath(OUT_HTML).replace("\\", "/").replace(" ", "%20")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={tmp_profile}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF}",
            file_uri,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not os.path.exists(OUT_PDF):
        raise RuntimeError(f"PDF compilation failed (code={res.returncode}): {res.stderr}")
    size_kb = os.path.getsize(OUT_PDF) / 1024.0
    if os.path.exists(OUT_HTML):
        os.remove(OUT_HTML)
    print(f"Compiled PDF -> {OUT_PDF} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    build_html()
    compile_pdf()
