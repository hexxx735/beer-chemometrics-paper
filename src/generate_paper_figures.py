"""
Generate Publication-Ready Figures (300 DPI PNG + Vector PDF) for Route A Journal Paper
=======================================================================================
Reads outputs from Experiments 1-5 and generates 4 clean multi-panel figures:
- Fig 1 (fig1_proxy_and_gate.png/.pdf):
  Panel A: Stale Hops Aging Proxy MAE & Conformal 90% Margin (Exp 1)
  Panel B: Style Classification Gate Accuracy vs Calibration Error ECE & Conformal Set Size (Exp 2)
- Fig 2 (fig2_dual_graph_and_ordinal.png/.pdf):
  Panel A: Multi-Output Prediction & LOGO Unseen-Style MAE + Conformal 90% Coverage (Exp 3A/3B)
  Panel B: Severe-Imbalance 7-Grade Ordinal Tail Recall Breakthrough (Exp 3C)
- Fig 3 (fig3_oracle_and_deconfounding.png/.pdf):
  Panel A: Semi-Synthetic Ground-Truth Oracle (Precision@3 & FDR@3 across 5 methods, Exp 4A)
  Panel B: Real 250-Beer Attribution Shift: Style-Invariant Direct Drivers vs Style-Confounded Markers (Exp 4B)
- Fig 4 (fig4_counterfactual_pareto.png/.pdf):
  Panel A: Counterfactual Sparsity-Accuracy-Safety Pareto Frontier (L0 vs Style Success & Stale Non-Increase, Exp 5)
  Panel B: Sensory Alignment Distance & Target Probability across Baselines vs Proposed SM-CSCE (Exp 5)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(PROJECT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def make_fig1():
    df1 = pd.read_csv(os.path.join(RES_DIR, "exp1_stale_hops_proxy.csv"))
    df2 = pd.read_csv(os.path.join(RES_DIR, "exp2_style_gate.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: Selected representative models from Exp 1
    keep1 = [
        "XGB-L1 [hops_only, p=77]",
        "XGB-L1 [full_225, p=225]",
        "Baseline: Training Median",
        "Quantile-L1(a=0.05) [aging_only, p=24]",
        "Paper Baseline: Ridge(a=1000) [full_225]",
        "RF-L1 [hops_only, p=77]",
        "Baseline: Training Mean",
    ]
    sub1 = df1[df1["model"].isin(keep1)].copy().sort_values("mae_mean", ascending=True)
    short_labels1 = {
        "XGB-L1 [hops_only, p=77]": "Proposed: XGB-L1\n(77 Hop features)",
        "XGB-L1 [full_225, p=225]": "XGB-L1\n(Full 225)",
        "Baseline: Training Median": "Training Median\nBaseline",
        "Quantile-L1(a=0.05) [aging_only, p=24]": "Quantile-L1\n(24 Aging)",
        "Paper Baseline: Ridge(a=1000) [full_225]": "Paper Baseline:\nRidge (225)",
        "RF-L1 [hops_only, p=77]": "RF-L1\n(77 Hops)",
        "Baseline: Training Mean": "Training Mean\nBaseline",
    }
    colors1 = ["#1f77b4" if "hops_only" in m and "XGB" in m else ("#d62728" if "Paper Baseline" in m else ("#7f7f7f" if "Baseline:" in m else "#aec7e8")) for m in sub1["model"]]
    y_pos = np.arange(len(sub1))
    ax1.barh(y_pos, sub1["mae_mean"], xerr=sub1["mae_std"], color=colors1, edgecolor="black", linewidth=0.6, capsize=3)
    ax1.axvline(df1.loc[df1["model"] == "Baseline: Training Median", "mae_mean"].values[0], color="#444444", linestyle="--", linewidth=1.2, label="Median threshold (0.2830)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([short_labels1[m] for m in sub1["model"]], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0.255, 0.324)
    ax1.set_xlabel("5×5 Repeated CV MAE (lower is better)")
    ax1.set_title("A. Domain-Guided L1 Aging Proxy (stale_hops)")
    for i, (_, row) in enumerate(sub1.iterrows()):
        val, sd = row["mae_mean"], row["mae_std"]
        ax1.text(val + sd + 0.0015, i, f"{val:.4f}", va="center", fontsize=8.5, fontweight="bold" if i == 0 else "normal")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=8.5)

    # Panel B: Exp 2 Accuracy vs ECE scatter (bubble size = Conformal 90% set size)
    keep2 = [
        "Paper Baseline: RidgeClassifier(a=100)",
        "Paper Baseline: ExtraTrees(400)",
        "Chemometrics: Shrinkage-LDA [Yeo-Johnson]",
        "Chemometrics: PLS-DA(18) + Shrinkage-LDA",
        "LogisticRegression(C=0.3) [YJ+Modules]",
        "XGBoost(d=3)",
        "Ensemble: LDA + LogReg + SVC + ET",
        "Hybrid: Flat Ensemble + Hierarchical",
    ]
    sub2 = df2[df2["model"].isin(keep2)].copy()
    offsets2 = {
        "Hybrid: Flat Ensemble + Hierarchical": (-0.052, 1.35),
        "Ensemble: LDA + LogReg + SVC + ET": (0.045, 0.25),
        "XGBoost(d=3)": (0.018, -0.35),
        "LogisticRegression(C=0.3) [YJ+Modules]": (0.018, -0.35),
        "Paper Baseline: ExtraTrees(400)": (-0.088, -1.65),
        "Chemometrics: PLS-DA(18) + Shrinkage-LDA": (-0.012, -1.65),
        "Chemometrics: Shrinkage-LDA [Yeo-Johnson]": (-0.115, 1.15),
        "Paper Baseline: RidgeClassifier(a=100)": (-0.085, 1.35),
    }
    for _, row in sub2.iterrows():
        m = row["model"]
        is_prop = m.startswith("Hybrid") or m.startswith("Ensemble")
        is_paper = m.startswith("Paper Baseline")
        col = "#1f77b4" if is_prop else ("#d62728" if is_paper else "#2ca02c" if "LDA" in m else "#7f7f7f")
        ax2.scatter(row["ece"], row["acc_mean"] * 100, s=row["cp90_set_size"] * 38, color=col, alpha=0.85, edgecolor="black", linewidth=0.8)
        lbl = (m.replace("Paper Baseline: ", "Paper: ")
                .replace("Chemometrics: ", "")
                .replace(" [Yeo-Johnson]", " (YJ)")
                .replace(" [YJ+Modules]", "")
                .replace("Ensemble: LDA + LogReg + SVC + ET", "Proposed Ensemble")
                .replace("Hybrid: Flat Ensemble + Hierarchical", "Proposed Hybrid\n(ECE=0.074, |C|=4.5)"))
        dx, dy = offsets2.get(m, (0.012, 0.4))
        ax2.text(row["ece"] + dx, row["acc_mean"] * 100 + dy, lbl, fontsize=8.0, fontweight="bold" if is_prop else "normal")
    ax2.set_xlabel("Expected Calibration Error ECE (lower is better)")
    ax2.set_ylabel("22-Style Top-1 OOF Accuracy (%)")
    ax2.set_title("B. Style Gate Accuracy vs Calibration (Bubble = 90% Conformal Set Size)")
    ax2.set_xlim(0.015, 0.46)
    ax2.set_ylim(41.5, 57.5)
    ax2.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_proxy_and_gate.png"), dpi=300)
    fig.savefig(os.path.join(FIG_DIR, "fig1_proxy_and_gate.pdf"))
    plt.close(fig)


def make_fig2():
    with open(os.path.join(RES_DIR, "exp3_dual_graph_summary.json")) as f:
        d3 = json.load(f)
    ord_df = pd.read_csv(os.path.join(RES_DIR, "exp3_ordinal_calibration.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: 50-target Macro Spearman & Conformal 90% Width
    cv_df = pd.DataFrame(d3["cv5x5"])
    keep3 = [
        "Proposed Ensemble: Dual-Graph + ET + RF",
        "ExtraTrees Multi-Output (250)",
        "Paper Baseline: Multi-Output RF (150)",
        "Ablation: Sensory-Graph G_Y only (lamY=80)",
        "Paper Baseline: Plain Ridge (lam0=1000)",
        "Chemometrics Baseline: PLS-R (12 comps)",
    ]
    sub3 = cv_df[cv_df["model"].isin(keep3)].sort_values("macro_mae")
    lbls3 = {
        "Proposed Ensemble: Dual-Graph + ET + RF": "Proposed Ensemble\n(Dual-Graph+ET+RF)",
        "ExtraTrees Multi-Output (250)": "ExtraTrees\nMulti-Output",
        "Paper Baseline: Multi-Output RF (150)": "Paper Baseline:\nMulti-Output RF",
        "Ablation: Sensory-Graph G_Y only (lamY=80)": "Sensory-Graph\nG_Y Linear",
        "Paper Baseline: Plain Ridge (lam0=1000)": "Paper Baseline:\nPlain Ridge",
        "Chemometrics Baseline: PLS-R (12 comps)": "Chemometrics:\nPLS-R (12)",
    }
    x = np.arange(len(sub3))
    w = 0.36
    b1 = ax1.bar(x - w / 2, sub3["macro_mae"], width=w, color="#1f77b4", edgecolor="black", linewidth=0.6, label="5×5 Macro MAE ↓")
    b2 = ax1.bar(x + w / 2, sub3["macro_spearman"], width=w, color="#ff7f0e", edgecolor="black", linewidth=0.6, label="5×5 Macro Spearman ↑")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbls3[m] for m in sub3["model"]], fontsize=7.8, rotation=24, ha="right")
    ax1.set_ylim(0.30, 0.46)
    ax1.set_ylabel("Score")
    ax1.set_title("A. 50-Target Multi-Output Prediction (90% Conformal Cov = 90.1–90.2%)")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel B: Severe-imbalance 7-grade ordinal recall (Paper RF & Proposed Ensemble)
    sub_o = ord_df[ord_df["backbone"] == "Proposed Ensemble"].copy()
    metrics = ["exact_hit", "macro_recall_7", "recall_g4", "recall_g5", "recall_g5_or_6"]
    m_labels = ["Exact Hit", "7-Grade\nMacro Recall", "Grade 4\nRecall", "Grade 5\nRecall", "Grades 5–6\nRecall"]
    x2 = np.arange(len(metrics))
    w2 = 0.25
    modes = [("naive_direct", "Naive Direct (Paper-like)", "#d62728"),
             ("variance_calibrated", "Variance-Restored Cal.", "#ff7f0e"),
             ("quantile_calibrated", "Quantile-Matched Cal.", "#1f77b4")]
    for idx_m, (mode, label, col) in enumerate(modes):
        vals = [sub_o.loc[sub_o["calibration"] == mode, met].values[0] * 100 for met in metrics]
        ax2.bar(x2 + (idx_m - 1) * w2, vals, width=w2, color=col, edgecolor="black", linewidth=0.6, label=label)
        for xi, v in enumerate(vals):
            if met_idx := (xi >= 2):
                ax2.text(xi + (idx_m - 1) * w2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_labels, fontsize=8.8)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 48)
    ax2.set_title("B. Fixing High-Grade Zero Recall via Leak-Free Ordinal Calibration")
    ax2.legend(frameon=False, fontsize=8.2)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_dual_graph_and_ordinal.png"), dpi=300)
    fig.savefig(os.path.join(FIG_DIR, "fig2_dual_graph_and_ordinal.pdf"))
    plt.close(fig)


def make_fig3():
    sim_df = pd.read_csv(os.path.join(RES_DIR, "exp4_semisynthetic_oracle.csv"))
    drv_df = pd.read_csv(os.path.join(RES_DIR, "exp4_real_driver_taxonomy.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Panel A: Semi-Synthetic Ground-Truth Oracle (Precision@3 vs FDR@3)
    x = np.arange(len(sim_df))
    w = 0.35
    short_m = ["Marginal\nSpearman", "Plain Ridge\n(Paper)", "ExtraTrees\nImp.", "DML\nRidge", "Proposed:\nDeconf+Module"]
    ax1.bar(x - w / 2, sim_df["module_Prec@3"] * 100, width=w, color="#1f77b4", edgecolor="black", linewidth=0.6, label="Module Precision@3 ↑")
    ax1.bar(x + w / 2, sim_df["module_FDR@3"] * 100, width=w, color="#d62728", edgecolor="black", linewidth=0.6, label="Module FDR@3 ↓")
    for i, (p_v, f_v) in enumerate(zip(sim_df["module_Prec@3"] * 100, sim_df["module_FDR@3"] * 100)):
        ax1.text(i - w / 2, p_v + 1.5, f"{p_v:.1f}%", ha="center", fontsize=8)
        ax1.text(i + w / 2, f_v + 1.5, f"{f_v:.1f}%", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_m, fontsize=8.8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("A. Semi-Synthetic Oracle (30 Trials, Real 225-Dim Covariance + 22 Styles)")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper center")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel B: Real Beer Style-Invariant Drivers vs Style-Confounded Markers scatter
    cat_colors = {
        "Style-Invariant Direct Driver": "#1f77b4",
        "Style-Confounded Marker": "#d62728",
        "Within-Style Masked Driver": "#2ca02c",
    }
    for cat, col in cat_colors.items():
        sub = drv_df[drv_df["category"] == cat]
        ax2.scatter(sub["pi_raw_mod"], sub["pi_deconf_mod"], color=col, alpha=0.82, s=55, edgecolor="black", linewidth=0.5, label=f"{cat} (n={len(sub)})")
    ax2.axvline(0.6, color="gray", linestyle="--", linewidth=1)
    ax2.axhline(0.6, color="gray", linestyle="--", linewidth=1)
    # Annotate key illustrative biochemical pairs
    annots = [
        ("sweetness", "GFS", (-0.36, -0.02)),
        ("X4vg", "X4VG", (-0.30, -0.14)),
        ("metallic", "iron", (-0.25, 0.05)),
        ("orange", "X1.alpha.terpineol", (-0.38, -0.05)),
        ("dms", "color.EBC.", (-0.22, 0.09)),
        ("lactic", "lactic_acid.mg.L.", (-0.27, -0.04)),
    ]
    for sens_k, comp_k, (dx, dy) in annots:
        hit = drv_df[(drv_df["sensory"] == sens_k) & (drv_df["rep_compound"] == comp_k)]
        if len(hit):
            r = hit.iloc[0]
            ax2.annotate(f"{sens_k} ← {comp_k}", (r["pi_raw_mod"], r["pi_deconf_mod"]),
                         xytext=(r["pi_raw_mod"] + dx, r["pi_deconf_mod"] + dy),
                         fontsize=7.8, arrowprops=dict(arrowstyle="->", lw=0.7, color="#333333"))
    ax2.set_xlabel("Raw Module Half-Sample Stability π (Style-Confounded)")
    ax2.set_ylabel("Style-Deconfounded Module Stability π (DML)")
    ax2.set_xlim(0.35, 1.06)
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_title("B. Disentangling Direct Drivers vs Style-Confounded Markers")
    ax2.legend(frameon=False, fontsize=8, loc="lower left")
    ax2.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_oracle_and_deconfounding.png"), dpi=300)
    fig.savefig(os.path.join(FIG_DIR, "fig3_oracle_and_deconfounding.pdf"))
    plt.close(fig)


def make_fig4():
    df5 = pd.read_csv(os.path.join(RES_DIR, "exp5_counterfactual_pareto.csv"))
    sm = df5[df5["method"].str.startswith("3. Proposed")].copy()
    cop = df5[df5["method"].str.contains("Dense Gaussian Copula")].iloc[0]
    proto = df5[df5["method"].str.contains("Dense Prototype")].iloc[0]
    src = df5[df5["method"].str.contains("Unedited Source")].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: Sparsity Pareto frontier (L0 edited vs Style Top-1 & Stale Non-Increase)
    ax1.plot(sm["mean_L0_edited"], sm["style_top1_rate"] * 100, "o-", color="#1f77b4", lw=2, markersize=7, label="Proposed SM-CSCE: Style Top-1 Gate (%)")
    ax1.plot(sm["mean_L0_edited"], sm["stale_noninc_rate"] * 100, "s--", color="#2ca02c", lw=2, markersize=6, label="Proposed SM-CSCE: Stale Non-Increase (%)")
    ax1.scatter([cop["mean_L0_edited"]], [cop["style_top1_rate"] * 100], marker="X", s=110, color="#d62728", zorder=5, label=f"Paper Dense Copula (L0=225, Top1={cop['style_top1_rate']*100:.0f}%)")
    ax1.scatter([cop["mean_L0_edited"]], [cop["stale_noninc_rate"] * 100], marker="^", s=95, color="#ff7f0e", zorder=5, label=f"Paper Dense Copula Stale Safe ({cop['stale_noninc_rate']*100:.0f}%)")
    ax1.set_xscale("log")
    ax1.set_xlabel("Number of Modified Compounds ||Δx||₀ (log scale, lower = more actionable)")
    ax1.set_ylabel("Success / Safety Rate (%)")
    ax1.set_ylim(-5, 110)
    ax1.set_title("A. Sparsity–Transfer–Safety Pareto Frontier (44 Transfers)")
    ax1.legend(frameon=False, fontsize=8, loc="lower right")
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Panel B: Sensory Alignment Distance & Calibrated P(target) comparison
    pick = [
        ("Unedited\nSource", src),
        ("Paper Dense\nCopula (225)", cop),
        ("Dense Proto\nShift (225)", proto),
        ("SM-CSCE\n(k=15)", sm[sm["method"].str.contains("k=15")].iloc[0]),
        ("SM-CSCE\n(k=25)", sm[sm["method"].str.contains("k=25")].iloc[0]),
        ("SM-CSCE\n(k=40)", sm[sm["method"].str.contains("k=40")].iloc[0]),
    ]
    labels = [p[0] for p in pick]
    sens_d = [p[1]["mean_sensory_dist"] for p in pick]
    p_tgt = [p[1]["mean_P_target"] for p in pick]

    x = np.arange(len(pick))
    ax2_r = ax2.twinx()
    ax2.bar(x - 0.18, sens_d, width=0.35, color="#1f77b4", edgecolor="black", linewidth=0.6, label="50-Dim Sensory Dist to Target ↓")
    ax2_r.bar(x + 0.18, p_tgt, width=0.35, color="#ff7f0e", edgecolor="black", linewidth=0.6, label="Calibrated P(Target Style) ↑")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 4.3)
    ax2_r.set_ylim(0, 1.12)
    ax2.set_ylabel("Sensory L2 Distance to Target Prototype ↓", color="#1f77b4")
    ax2_r.set_ylabel("Mean Calibrated Target Probability ↑", color="#ff7f0e")
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("B. Sensory Fidelity & Target Style Confidence (All Chem Viol = 0)")
    lines1, l1 = ax2.get_legend_handles_labels()
    lines2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, l1 + l2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=8, loc="upper right")

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_counterfactual_pareto.png"), dpi=300)
    fig.savefig(os.path.join(FIG_DIR, "fig4_counterfactual_pareto.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated 4 publication-ready figures (PNG + PDF) in", FIG_DIR)
