#!/usr/bin/env python3
"""
generate_plots_and_tables.py
============================
Aggregates all actual baseline and QCHE run outputs into:
  - results/baseline_results.csv
  - results/final_metrics.csv
  - results/latency.csv
and generates all Section 7.4 / Section 9 figures in figures/:
  - recall_vs_budget.png
  - per_query_delta.png
  - latency_vs_effectiveness.png
  - ablation.png
  - budget_vs_entropy.png
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
RAW_BASE = os.path.join(PROJECT_ROOT, "results", "raw_baseline")
RAW_QCHE = os.path.join(PROJECT_ROOT, "results", "raw_qche")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def build_baseline_table():
    rows = []
    # Note: for dl19_c50_s10, bm25_monot5.c50 had its stats overwritten in runtime_stats.csv by the
    # pre-fix dummy validation pass; actual logged stats from dl19_c50_s10.log are used if avg_docs_scored == 0.
    dl19_c50_fix = {
        "bm25_monot5.c50": {"avg_docs_scored_per_query": 48.95, "latency_ms_per_query": 847.21}
    }

    for dl in [19, 20]:
        for c, s in [(50, 10), (100, 30), (1000, 300)]:
            d = os.path.join(RAW_BASE, f"dl{dl}_c{c}_s{s}")
            agg_path = os.path.join(d, "aggregate_metrics.csv")
            rt_path = os.path.join(d, "runtime_stats.csv")
            if not os.path.exists(agg_path):
                continue
            agg = pd.read_csv(agg_path)
            rt = pd.read_csv(rt_path).set_index("method") if os.path.exists(rt_path) else pd.DataFrame()
            for _, r in agg.iterrows():
                name = r["name"]
                avg_docs = rt.loc[name, "avg_docs_scored_per_query"] if (not rt.empty and name in rt.index) else np.nan
                lat = rt.loc[name, "latency_ms_per_query"] if (not rt.empty and name in rt.index) else np.nan
                if dl == 19 and c == 50 and name in dl19_c50_fix and (pd.isna(avg_docs) or avg_docs == 0):
                    avg_docs = dl19_c50_fix[name]["avg_docs_scored_per_query"]
                    lat = dl19_c50_fix[name]["latency_ms_per_query"]
                rows.append({
                    "Dataset": f"DL{dl}",
                    "Method": name,
                    "Budget": c,
                    "Top_s": s,
                    "Avg_Docs_Scored": avg_docs,
                    "nDCG@10": round(float(r["nDCG@10"]), 4),
                    "nDCG@c": round(float(r[f"nDCG@{c}"]), 4),
                    "Recall@c": round(float(r[f"R(rel=2)@{c}"]), 4),
                    "Latency_ms_per_query": lat,
                })
    df = pd.DataFrame(rows)
    out_csv = os.path.join(PROJECT_ROOT, "results", "baseline_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows -> {out_csv}")
    return df


def build_qche_tables():
    all_sum = []
    for dl in [19, 20]:
        for c in [50, 100]:
            p = os.path.join(RAW_QCHE, f"dl{dl}_c{c}", "ablation_summary.csv")
            if os.path.exists(p):
                df = pd.read_csv(p)
                df = df.rename(columns={
                    f"nDCG@{c}": "nDCG@c",
                    f"R(rel=2)@{c}": "Recall@c",
                })
                all_sum.append(df)
        p_v2 = os.path.join(RAW_QCHE, f"v2_dl{dl}_c100", "v2_summary.csv")
        if os.path.exists(p_v2):
            df2 = pd.read_csv(p_v2)
            df2 = df2[df2["method"] != "A_QuAM_Laff"].copy()
            df2 = df2.rename(columns={
                "nDCG@100": "nDCG@c",
                "R(rel=2)@100": "Recall@c",
            })
            df2["scorer_calls"] = np.nan
            all_sum.append(df2)
    if not all_sum:
        print("No QCHE ablation summaries found yet.")
        return None
    full = pd.concat(all_sum, ignore_index=True)
    final_path = os.path.join(PROJECT_ROOT, "results", "final_metrics.csv")
    full.to_csv(final_path, index=False)

    lat_df = full[["dataset", "method", "budget_param", "avg_docs_scored", "latency_ms_per_query", "total_time_s", "scorer_calls"]]
    lat_path = os.path.join(PROJECT_ROOT, "results", "latency.csv")
    lat_df.to_csv(lat_path, index=False)
    print(f"Saved {len(full)} rows -> {final_path} and {lat_path}")
    return full


def plot_recall_vs_budget(base_df: pd.DataFrame, qche_df: pd.DataFrame = None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    method_prefixes = [
        ("bm25_monot5", "BM25→MonoT5", "--", "o", "#444444"),
        ("GAR.", "GAR (Gc)", "-.", "^", "#d62728"),
        ("QuAM.", "QuAM (Gc)", "-.", "s", "#1f77b4"),
        ("GAR_Laff", "GAR + Laff (Gₐ)", "-", "d", "#ff7f0e"),
        ("QuAM_Laff", "QuAM + Laff (Gₐ)", "-", "*", "#2ca02c"),
    ]

    for col_idx, dl in enumerate(["DL19", "DL20"]):
        sub = base_df[base_df["Dataset"] == dl]
        ax_rec = axes[0, col_idx]
        ax_ndcg = axes[1, col_idx]
        for pref, label, ls, mk, color in method_prefixes:
            m_sub = sub[sub["Method"].str.startswith(pref)].sort_values("Budget")
            if len(m_sub) == 0:
                continue
            ax_rec.plot(m_sub["Budget"], m_sub["Recall@c"], linestyle=ls, marker=mk, label=label, color=color, linewidth=2)
            ax_ndcg.plot(m_sub["Budget"], m_sub["nDCG@10"], linestyle=ls, marker=mk, label=label, color=color, linewidth=2)

        if qche_df is not None:
            q_sub = qche_df[(qche_df["dataset"] == dl) & (qche_df["method"] == "F_QCHE_Full")].sort_values("budget_param")
            if len(q_sub) > 0:
                ax_rec.scatter(q_sub["budget_param"], q_sub["Recall@c"], marker="P", s=110, color="#9467bd", zorder=6, label="QCHE v1 Full")
                ax_ndcg.scatter(q_sub["budget_param"], q_sub["nDCG@10"], marker="P", s=110, color="#9467bd", zorder=6, label="QCHE v1 Full")
            v2_sub = qche_df[(qche_df["dataset"] == dl) & (qche_df["method"] == "G2_RRF_Full_v2")].sort_values("budget_param")
            if len(v2_sub) > 0:
                ax_rec.scatter(v2_sub["budget_param"], v2_sub["Recall@c"], marker="D", s=110, color="#e377c2", edgecolor="black", zorder=7, label="QCHE v2 RRF")
                ax_ndcg.scatter(v2_sub["budget_param"], v2_sub["nDCG@10"], marker="D", s=110, color="#e377c2", edgecolor="black", zorder=7, label="QCHE v2 RRF")

        for ax, ylabel in [(ax_rec, "R(rel=2)@c"), (ax_ndcg, "nDCG@10")]:
            ax.set_xscale("log")
            ax.set_xticks([50, 100, 1000])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_xlabel("Reranking Budget c")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{dl} — {ylabel} vs. Budget")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "recall_vs_budget.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_ablation_and_latency(qche_df: pd.DataFrame, budget: int = 100):
    sub = qche_df[qche_df["budget_param"] == budget]
    if len(sub) == 0:
        return

    # 1. Ablation bar chart
    order = ["A_QuAM_Laff", "B_QuAM_BM25", "C_QuAM_Dense", "D_Hybrid_Fixed", "E_QuAM_AdaptBudget", "F_QCHE_Full"]
    labels = ["A. QuAM+Laff", "B. +BM25", "C. +Dense", "D. Hybrid Fixed", "E. +AdaptBudget", "F. Full QCHE"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(order))
    width = 0.35

    for idx, metric in enumerate(["Recall@c", "nDCG@10"]):
        ax = axes[idx]
        for j, dl in enumerate(["DL19", "DL20"]):
            dsub = sub[sub["dataset"] == dl].set_index("method")
            vals = [float(dsub.loc[m, metric]) if m in dsub.index else 0.0 for m in order]
            bars = ax.bar(x + (j - 0.5) * width, vals, width, label=dl)
            for b in bars:
                h = b.get_height()
                if h > 0:
                    ax.annotate(f"{h:.3f}", xy=(b.get_x() + b.get_width() / 2, h),
                                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel(metric)
        ax.set_title(f"Ablation Study (c={budget}) — {metric}")
        ax.set_ylim(0, max(0.92, sub[metric].max() + 0.16))
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper right", ncol=2, fontsize=8)

    plt.tight_layout()
    out_ab = os.path.join(FIG_DIR, "ablation.png")
    plt.savefig(out_ab, dpi=180)
    plt.close(fig)
    print(f"Saved {out_ab}")

    # 2. Latency vs Effectiveness
    offsets = {
        "BM25_MonoT5": (6, 4),
        "A_QuAM_Laff": (6, 4),
        "B_QuAM_BM25": (6, 6),
        "C_QuAM_Dense": (-6, -12),
        "D_Hybrid_Fixed": (-6, -2),
        "E_QuAM_AdaptBudget": (6, -10),
        "F_QCHE_Full": (-6, 8),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for idx, dl in enumerate(["DL19", "DL20"]):
        ax = axes[idx]
        dsub = sub[sub["dataset"] == dl]
        for _, r in dsub.iterrows():
            m = r["method"]
            dx, dy = offsets.get(m, (5, 4))
            ha = "right" if dx < 0 else "left"
            ax.scatter(r["latency_ms_per_query"], r["Recall@c"], s=90)
            ax.annotate(m, (r["latency_ms_per_query"], r["Recall@c"]),
                        textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8)
        ax.set_xlabel("Mean Latency (ms / query)")
        ax.set_ylabel(f"R(rel=2)@{budget}")
        ax.set_title(f"{dl} (c={budget}) — Latency vs. Recall")
        x_pad = (dsub["latency_ms_per_query"].max() - dsub["latency_ms_per_query"].min()) * 0.12
        y_pad = (dsub["Recall@c"].max() - dsub["Recall@c"].min()) * 0.12
        ax.set_xlim(dsub["latency_ms_per_query"].min() - x_pad, dsub["latency_ms_per_query"].max() + x_pad * 1.4)
        ax.set_ylim(dsub["Recall@c"].min() - y_pad, dsub["Recall@c"].max() + y_pad)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_lat = os.path.join(FIG_DIR, "latency_vs_effectiveness.png")
    plt.savefig(out_lat, dpi=180)
    plt.close(fig)
    print(f"Saved {out_lat}")


def plot_per_query_delta_and_entropy(budget: int = 100):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    has_any = False
    for idx, dl in enumerate([19, 20]):
        pq_path = os.path.join(RAW_QCHE, f"dl{dl}_c{budget}", "perquery_ablation.csv")
        if not os.path.exists(pq_path):
            continue
        has_any = True
        pq = pd.read_csv(pq_path)
        ref = pq[pq["method"] == "A_QuAM_Laff"].set_index("qid")[f"R(rel=2)@{budget}"]
        cur = pq[pq["method"] == "F_QCHE_Full"].set_index("qid")[f"R(rel=2)@{budget}"]
        delta = (cur - ref).sort_values()
        colors = ["#d62728" if v < 0 else ("#2ca02c" if v > 0 else "#aaaaaa") for v in delta.values]
        ax = axes[idx]
        ax.bar(range(len(delta)), delta.values, color=colors)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"DL{dl} (c={budget}): Per-Query ΔR(rel=2) (Full QCHE − QuAM_Laff)")
        ax.set_xlabel("Queries (sorted)")
        ax.set_ylabel("Δ R(rel=2)@c")
        ax.grid(True, axis="y", alpha=0.3)
    if has_any:
        plt.tight_layout()
        out_pq = os.path.join(FIG_DIR, "per_query_delta.png")
        plt.savefig(out_pq, dpi=180)
        plt.close(fig)
        print(f"Saved {out_pq}")
    else:
        plt.close(fig)

    # Budget vs Entropy
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    has_log = False
    for idx, dl in enumerate([19, 20]):
        log_path = os.path.join(RAW_QCHE, f"dl{dl}_c{budget}", "qche_query_logs.csv")
        if not os.path.exists(log_path):
            continue
        logs = pd.read_csv(log_path)
        sub = logs[logs["variant"] == "F_QCHE_Full"]
        if len(sub) == 0:
            continue
        has_log = True
        ax = axes[idx]
        ax.scatter(sub["entropy_u"], sub["assigned_budget"], alpha=0.8, color="#9467bd")
        ax.set_xlabel("Normalized Warm-up Entropy u(q)")
        ax.set_ylabel("Assigned Budget c(q)")
        ax.set_title(f"DL{dl} (c≈{budget}): Assigned Budget vs. Uncertainty u(q)")
        ax.set_xlim(0.18, 1.06)
        ax.set_ylim(50, 124)
        ax.grid(True, alpha=0.3)
        # Annotate min, median, max entropy queries without clipping
        sub_s = sub.sort_values("entropy_u")
        for pos, row in zip(["low", "mid", "high"], [sub_s.iloc[0], sub_s.iloc[len(sub_s) // 2], sub_s.iloc[-1]]):
            lbl = str(row["query"])[:26] + ("..." if len(str(row["query"])) > 26 else "")
            if pos == "high":
                xytext, ha = (-6, -12), "right"
            elif pos == "mid":
                xytext, ha = (-6, 5), "right"
            else:
                xytext, ha = (6, 4), "left"
            ax.annotate(lbl, (row["entropy_u"], row["assigned_budget"]),
                        textcoords="offset points", xytext=xytext, ha=ha, fontsize=7.5)
    if has_log:
        plt.tight_layout()
        out_ent = os.path.join(FIG_DIR, "budget_vs_entropy.png")
        plt.savefig(out_ent, dpi=180)
        plt.close(fig)
        print(f"Saved {out_ent}")
    else:
        plt.close(fig)


def plot_v1_vs_v2(budget: int = 100):
    frames = []
    for dl in [19, 20]:
        p = os.path.join(RAW_QCHE, f"v2_dl{dl}_c{budget}", "v2_summary.csv")
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    if not frames:
        return
    df = pd.concat(frames, ignore_index=True)
    order = ["A_QuAM_Laff", "D_Hybrid_v1", "G_RRF_Fast64_v2", "G2_RRF_Full_v2", "H_RRF_Disagree_v2"]
    labels = ["QuAM+Laff\n(Paper)", "QCHE v1\n(Min-Max)", "QCHE v2\n(RRF+Top64)", "QCHE v2\n(RRF Full)", "QCHE v2\n(Disagree)"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    x = np.arange(len(order))
    width = 0.35

    for idx, (col, title) in enumerate([
        ("R(rel=2)@100", "Recall (R(rel=2)@100)"),
        ("nDCG@100", "nDCG@100"),
        ("nDCG@10", "nDCG@10"),
    ]):
        ax = axes[idx]
        for j, dl in enumerate(["DL19", "DL20"]):
            dsub = df[df["dataset"] == dl].set_index("method")
            vals = [float(dsub.loc[m, col]) if m in dsub.index else 0.0 for m in order]
            bars = ax.bar(x + (j - 0.5) * width, vals, width, label=dl)
            for b in bars:
                h = b.get_height()
                ax.annotate(f"{h:.4f}", xy=(b.get_x() + b.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel(col)
        ax.set_title(title)
        ax.set_ylim(0.5, 0.85)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper right", ncol=2, fontsize=8)

    plt.suptitle("Paper Baseline vs. QCHE v1 vs. QCHE v2 (RRF + FP16) at c=100", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "v1_vs_v2_comparison.png")
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    base_df = build_baseline_table()
    qche_df = build_qche_tables()
    plot_recall_vs_budget(base_df, qche_df)
    if qche_df is not None:
        plot_ablation_and_latency(qche_df, budget=100)
        plot_per_query_delta_and_entropy(budget=100)
    plot_v1_vs_v2(budget=100)


if __name__ == "__main__":
    main()
