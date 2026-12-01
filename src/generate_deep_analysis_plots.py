#!/usr/bin/env python3
"""
generate_deep_analysis_plots.py
===============================
Generates 5 deeper analytical figures from saved DL19 & DL20 experiment outputs:
  1. figures/v2_per_query_delta.png      - Sorted per-query ΔR(rel=2)@100 for G2_RRF_Full_v2 - QuAM_Laff
  2. figures/aspect_drift_recovery.png   - Case-study comparison (BM25 vs QuAM_Laff vs QCHE v2 RRF)
  3. figures/v1_vs_v2_pareto.png         - Latency vs Recall@100 Pareto frontier (v1 + v2)
  4. figures/budget_signal_comparison.png- Entropy (v1) vs Rank-Disagreement (v2) distributions
  5. figures/query_feature_correlations.png - Correlation matrix of query properties & retrieval gains
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
RAW_QCHE = os.path.join(PROJECT_ROOT, "results", "raw_qche")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def plot_v2_per_query_delta():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    # Load DL19 query text map if available
    qa_path = os.path.join(PROJECT_ROOT, "analysis", "query_analysis.csv")
    qtext_map = {}
    if os.path.exists(qa_path):
        qa = pd.read_csv(qa_path)
        qa["qid"] = qa["qid"].astype(str)
        qtext_map = dict(zip(qa["qid"], qa["query"]))

    for idx, dl in enumerate([19, 20]):
        p = os.path.join(RAW_QCHE, f"v2_dl{dl}_c100", "v2_perquery.csv")
        df = pd.read_csv(p)
        df["qid"] = df["qid"].astype(str)
        ref = df[df["method"] == "A_QuAM_Laff"].set_index("qid")["R(rel=2)@100"]
        cur = df[df["method"] == "G2_RRF_Full_v2"].set_index("qid")["R(rel=2)@100"]
        delta = (cur - ref).sort_values()

        wins = int((delta > 1e-9).sum())
        losses = int((delta < -1e-9).sum())
        ties = int(len(delta) - wins - losses)

        colors = ["#d62728" if v < -1e-9 else ("#2ca02c" if v > 1e-9 else "#bbbbbb") for v in delta.values]
        ax = axes[idx]
        ax.bar(range(len(delta)), delta.values, color=colors, width=0.8)
        ax.axhline(0, color="black", linewidth=0.9)
        ax.axhline(delta.mean(), color="#1f77b4", linestyle="--", linewidth=1.4, label=f"Mean Δ = {delta.mean():+.4f}")

        ax.set_title(f"DL{dl} (c=100): G2_RRF_Full_v2 − QuAM_Laff\nWins: {wins} | Ties: {ties} | Losses: {losses}", fontsize=11)
        ax.set_xlabel("Queries (sorted by Δ Recall)")
        ax.set_ylabel("Δ R(rel=2)@100")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)

        # Annotate top 2 gains (offset cleanly) and worst 1 loss
        y_span = max(abs(delta.max()), abs(delta.min()), 0.1)
        ax.set_ylim(delta.min() - 0.26 * y_span, delta.max() + 0.24 * y_span)
        annot_specs = [
            (0, (4, -6), "left", "top"),
            (len(delta) - 1, (-2, 6), "right", "bottom"),
            (len(delta) - 2, (-55, -2), "right", "top"),
        ]
        for rank_i, offset, ha, va in annot_specs:
            qid = delta.index[rank_i]
            val = delta.iloc[rank_i]
            q_lbl = f"qid {qid}"
            if qid in qtext_map:
                qt = qtext_map[qid]
                q_lbl = f"{qt[:18]}..." if len(qt) > 18 else qt
            ax.annotate(f"{q_lbl}\n({val:+.3f})", (rank_i, val),
                        textcoords="offset points", xytext=offset, ha=ha, va=va, fontsize=7.5)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "v2_per_query_delta.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_aspect_drift_recovery():
    pq_v1 = pd.read_csv(os.path.join(RAW_QCHE, "dl19_c100", "perquery_ablation.csv"))
    pq_v2 = pd.read_csv(os.path.join(RAW_QCHE, "v2_dl19_c100", "v2_perquery.csv"))
    pq_v1["qid"] = pq_v1["qid"].astype(str)
    pq_v2["qid"] = pq_v2["qid"].astype(str)

    cases = [
        ("1113437", "Spruce physical desc.\n(Aspect Drift)"),
        ("1112341", "Thai daily life\n(Aspect Drift)"),
        ("47923", "Axon terminals\n(Aspect Drift)"),
        ("833860", "Swiss food\n(Big Rescue)"),
        ("1106007", "Define visceral\n(Lexical Variant)"),
        ("1037798", "Who is Robert Gray\n(Full Recall)"),
    ]

    bm25 = pq_v1[pq_v1["method"] == "BM25_MonoT5"].set_index("qid")["R(rel=2)@100"]
    quam = pq_v2[pq_v2["method"] == "A_QuAM_Laff"].set_index("qid")["R(rel=2)@100"]
    v1 = pq_v2[pq_v2["method"] == "D_Hybrid_v1"].set_index("qid")["R(rel=2)@100"]
    v2 = pq_v2[pq_v2["method"] == "G2_RRF_Full_v2"].set_index("qid")["R(rel=2)@100"]

    x = np.arange(len(cases))
    w = 0.2
    fig, ax = plt.subplots(figsize=(13, 5.4))

    series = [
        ("BM25→MonoT5", bm25, "#555555", -1.5 * w),
        ("QuAM + Laff (Paper)", quam, "#2ca02c", -0.5 * w),
        ("QCHE v1 (Min-Max)", v1, "#9467bd", 0.5 * w),
        ("QCHE v2 (RRF Full)", v2, "#e377c2", 1.5 * w),
    ]
    for label, s, color, offset in series:
        vals = [float(s.loc[q]) for q, _ in cases]
        bars = ax.bar(x + offset, vals, w, label=label, color=color, edgecolor="black", linewidth=0.4)
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax.axvline(2.5, color="#888888", linestyle="--", linewidth=1.2)
    ax.text(1.0, 1.11, "← QuAM Aspect-Drift Failures (QCHE Recovers)", ha="center", fontsize=10, fontweight="bold", color="#b02a2a")
    ax.text(4.0, 1.11, "QuAM Strong Rescues (Preserved / Extended) →", ha="center", fontsize=10, fontweight="bold", color="#1b6b1b")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cases], fontsize=9)
    ax.set_ylabel("R(rel=2)@100")
    ax.set_title("DL19 Case-Study Diagnostic (c=100): Fixing Aspect Drift While Preserving Graph Rescues", fontsize=12, pad=30)
    ax.set_ylim(0, 1.20)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, fontsize=9, frameon=True)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "aspect_drift_recovery.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_v1_vs_v2_pareto():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Label offsets (dx, dy) tailored per dataset to eliminate overlaps
    offsets_dl19 = {
        "BM25_MonoT5": (8, 4),
        "A_QuAM_Laff": (8, -6),
        "D_Hybrid_v1": (-8, -10),
        "G_RRF_Fast64_v2": (-8, 6),
        "G2_RRF_Full_v2": (-8, 6),
        "H_RRF_Disagree_v2": (8, -4),
    }
    offsets_dl20 = {
        "BM25_MonoT5": (8, 4),
        "A_QuAM_Laff": (8, -8),
        "D_Hybrid_v1": (-8, 6),
        "G_RRF_Fast64_v2": (-8, 8),
        "G2_RRF_Full_v2": (-8, 4),
        "H_RRF_Disagree_v2": (-8, -14),
    }
    colors = {
        "BM25_MonoT5": "#444444",
        "A_QuAM_Laff": "#2ca02c",
        "D_Hybrid_v1": "#9467bd",
        "G_RRF_Fast64_v2": "#1f77b4",
        "G2_RRF_Full_v2": "#e377c2",
        "H_RRF_Disagree_v2": "#ff7f0e",
    }

    for idx, (dl, offsets) in enumerate([(19, offsets_dl19), (20, offsets_dl20)]):
        v1 = pd.read_csv(os.path.join(RAW_QCHE, f"dl{dl}_c100", "ablation_summary.csv"))
        v2 = pd.read_csv(os.path.join(RAW_QCHE, f"v2_dl{dl}_c100", "v2_summary.csv"))
        bm = v1[v1["method"] == "BM25_MonoT5"]
        df = pd.concat([bm, v2], ignore_index=True)

        ax = axes[idx]
        for _, r in df.iterrows():
            m = r["method"]
            dx, dy = offsets.get(m, (6, 4))
            ha = "right" if dx < 0 else "left"
            ax.scatter(r["latency_ms_per_query"], r["R(rel=2)@100"], s=115, color=colors.get(m, "#333333"), edgecolor="black", zorder=5)
            ax.annotate(m, (r["latency_ms_per_query"], r["R(rel=2)@100"]),
                        textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8.5, fontweight="bold" if "G2" in m or "G_" in m else "normal")

        # Draw Pareto front (non-dominated points: min latency, max recall)
        pts = df[["latency_ms_per_query", "R(rel=2)@100"]].sort_values("latency_ms_per_query").to_numpy()
        pareto = []
        best_r = -1.0
        for lat, rec in pts:
            if rec > best_r:
                pareto.append((lat, rec))
                best_r = rec
        if len(pareto) >= 2:
            px, py = zip(*pareto)
            ax.plot(px, py, linestyle="--", color="#1f77b4", alpha=0.6, linewidth=1.6, label="Pareto Frontier")

        x_min, x_max = df["latency_ms_per_query"].min(), df["latency_ms_per_query"].max()
        y_min, y_max = df["R(rel=2)@100"].min(), df["R(rel=2)@100"].max()
        ax.set_xlim(x_min - (x_max - x_min) * 0.16, x_max + (x_max - x_min) * 0.22)
        ax.set_ylim(y_min - (y_max - y_min) * 0.12, y_max + (y_max - y_min) * 0.14)
        ax.set_xlabel("Mean Uncached Latency (ms / query)")
        ax.set_ylabel("R(rel=2)@100")
        ax.set_title(f"DL{dl} (c=100) — Latency vs. Recall Pareto Frontier")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "v1_vs_v2_pareto.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_budget_signal_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for idx, dl in enumerate([19, 20]):
        l1 = pd.read_csv(os.path.join(RAW_QCHE, f"dl{dl}_c100", "qche_query_logs.csv"))
        l2 = pd.read_csv(os.path.join(RAW_QCHE, f"v2_dl{dl}_c100", "v2_query_logs.csv"))
        u_ent = l1[l1["variant"] == "F_QCHE_Full"]["entropy_u"].dropna()
        u_dis = l2[l2["variant"] == "H_RRF_Disagree_v2"]["entropy_u"].dropna()

        ax = axes[idx]
        bins = np.linspace(0, 1, 16)
        ax.hist(u_ent, bins=bins, alpha=0.55, color="#9467bd", edgecolor="black", label=f"v1 Entropy u(q) (mean={u_ent.mean():.2f})")
        ax.hist(u_dis, bins=bins, alpha=0.55, color="#ff7f0e", edgecolor="black", label=f"v2 Rank-Disagree u(q) (mean={u_dis.mean():.2f})")
        ax.axvline(u_ent.mean(), color="#6b3fa0", linestyle="--", linewidth=1.6)
        ax.axvline(u_dis.mean(), color="#c45a00", linestyle="--", linewidth=1.6)
        ax.set_xlabel("Normalized Uncertainty / Disagreement Signal u(q)")
        ax.set_ylabel("Number of Queries")
        ax.set_title(f"DL{dl} (c=100): v1 Entropy vs. v2 Rank-Disagreement")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "budget_signal_comparison.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_query_feature_correlations():
    qa = pd.read_csv(os.path.join(PROJECT_ROOT, "analysis", "query_analysis.csv"))
    qa = qa[qa["budget"] == 100].copy()
    qa["qid"] = qa["qid"].astype(str)

    pq_v2 = pd.read_csv(os.path.join(RAW_QCHE, "v2_dl19_c100", "v2_perquery.csv"))
    pq_v2["qid"] = pq_v2["qid"].astype(str)
    g2 = pq_v2[pq_v2["method"] == "G2_RRF_Full_v2"].set_index("qid")["R(rel=2)@100"]

    l2 = pd.read_csv(os.path.join(RAW_QCHE, "v2_dl19_c100", "v2_query_logs.csv"))
    l2["qid"] = l2["qid"].astype(str)
    dis = l2[l2["variant"] == "H_RRF_Disagree_v2"].set_index("qid")["entropy_u"]

    qa = qa.set_index("qid")
    qa["qche_v2_recall"] = g2
    qa["v2_minus_quam"] = qa["qche_v2_recall"] - qa["quam_laff_recall"]
    qa["v2_minus_bm25"] = qa["qche_v2_recall"] - qa["bm25_recall"]
    qa["rank_disagree_u"] = dis

    cols = {
        "query_words": "Query Words",
        "num_rel2_total": "# Rel>=2 Docs",
        "bm25_recall": "BM25 Recall@100",
        "entropy_T1": "MonoT5 Entropy u",
        "rank_disagree_u": "Rank Disagree u",
        "recall_delta": "QuAM - BM25",
        "v2_minus_quam": "QCHE_v2 - QuAM",
        "v2_minus_bm25": "QCHE_v2 - BM25",
    }
    corr_df = qa[list(cols.keys())].rename(columns=cols).corr()

    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, ax=ax, annot_kws={"size": 8.5})
    ax.set_title("DL19 (c=100) Query Feature & Retrieval Gain Correlations", fontsize=12, pad=12)
    plt.xticks(rotation=30, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "query_feature_correlations.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    plot_v2_per_query_delta()
    plot_aspect_drift_recovery()
    plot_v1_vs_v2_pareto()
    plot_budget_signal_comparison()
    plot_query_feature_correlations()


if __name__ == "__main__":
    main()
