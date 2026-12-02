"""
Generate Publication-Ready Supplementary Figure S1 (3-Panel Robustness & Reviewer-Defense Diagnostics)
======================================================================================================
Panel A (Exp 8): Nonlinear + Interaction Semi-Synthetic Oracle FDR@3 across Beer, DREAM, Wine
Panel B (Exp 9): Nested Inner-CV Adaptive Stacking Weights & Conformal Width across Regimes
Panel C (Exp 10): Unseen-Group Shift (LOGO 22 Beer Styles & LOCO 6 DREAM Classes) 90% Conformal Coverage
"""

import os
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(PROJECT_DIR, "figures")
MAN_FIG_DIR = os.path.join(PROJECT_DIR, "manuscript", "figures")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.8,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main():
    df8 = pd.read_csv(os.path.join(RES_DIR, "exp8_nonlinear_oracle.csv"))
    with open(os.path.join(RES_DIR, "exp9_nested_stacking.json")) as f:
        d9 = json.load(f)
    df10 = pd.read_csv(os.path.join(RES_DIR, "exp10_logo_weighted_conformal.csv"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 4.8))

    # --- Panel A: Nonlinear + Interaction Oracle FDR@3 ---
    ds_order = ["Belgian Beer (n=250, p=225)", "DREAM Olfaction (n=338, p=206)", "UCI Wine Quality (n=800 sub, p=11)"]
    ds_short = ["Belgian Beer\n(p=225)", "DREAM\n(p=206)", "UCI Wine\n(p=11)"]
    m_order = [
        ("2. Plain Ridge (no deconf.)", "Plain Ridge", "#d62728"),
        ("3. Plain ExtraTrees (no deconf.)", "Plain ExtraTrees", "#ff7f0e"),
        ("4. Deconfounded DML + ExtraTrees (nonlinear)", "DML + ExtraTrees", "#2ca02c"),
        ("5. Deconfounded DML + Size-Norm Module (hybrid)", "DML Hybrid Mod.", "#1f77b4"),
    ]
    x1 = np.arange(3)
    w1 = 0.19
    for idx_m, (mfull, mshort, col) in enumerate(m_order):
        vals = [df8.loc[(df8["dataset"] == ds) & (df8["method"] == mfull), "module_FDR@3"].values[0] * 100 for ds in ds_order]
        ax1.bar(x1 + (idx_m - 1.5) * w1, vals, width=w1, color=col, edgecolor="black", lw=0.6, label=mshort)
        for i, v in enumerate(vals):
            ax1.text(i + (idx_m - 1.5) * w1, v + 1.4, f"{v:.1f}%", ha="center", fontsize=7.2, fontweight="bold" if idx_m >= 2 else "normal")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(ds_short, fontsize=8.8)
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("Nonlinear Oracle FDR@3 (%) ↓")
    ax1.set_title("A. Nonlinear + Synergy Oracle (30 Trials)")
    ax1.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)

    # --- Panel B: Nested Inner-CV Adaptive Stacking Weights (Stacked Bar across regimes) ---
    lw = d9["learned_weights"]
    # Map weights into 3 universal families: Linear/Dual-Graph, ExtraTrees, RF/XGB
    w_lin = [
        lw["Beer"]["mean_weights"].get("Dual-Graph Linear", 0.0) * 100,
        lw["DREAM"]["mean_weights"].get("Dual-Graph Linear", 0.0) * 100,
        lw["Wine"]["mean_weights"].get("Ridge", 0.0) * 100,
    ]
    w_et = [
        lw["Beer"]["mean_weights"].get("ExtraTrees", 0.0) * 100,
        lw["DREAM"]["mean_weights"].get("ExtraTrees", 0.0) * 100,
        lw["Wine"]["mean_weights"].get("ExtraTrees", 0.0) * 100,
    ]
    w_other = [
        lw["Beer"]["mean_weights"].get("RandomForest", 0.0) * 100,
        lw["DREAM"]["mean_weights"].get("RandomForest", 0.0) * 100,
        (lw["Wine"]["mean_weights"].get("RandomForest", 0.0) + lw["Wine"]["mean_weights"].get("XGBoost-L2", 0.0) + lw["Wine"]["mean_weights"].get("XGBoost-L1", 0.0)) * 100,
    ]
    x2 = np.arange(3)
    ax2.bar(x2, w_lin, width=0.52, color="#1f77b4", edgecolor="black", lw=0.6, label="Dual-Graph / Linear")
    ax2.bar(x2, w_et, width=0.52, bottom=w_lin, color="#ff7f0e", edgecolor="black", lw=0.6, label="ExtraTrees")
    ax2.bar(x2, w_other, width=0.52, bottom=np.array(w_lin) + np.array(w_et), color="#2ca02c", edgecolor="black", lw=0.6, label="RF / XGBoost")
    for i in range(3):
        if w_lin[i] >= 6:
            ax2.text(i, w_lin[i] / 2, f"{w_lin[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if w_et[i] >= 6:
            ax2.text(i, w_lin[i] + w_et[i] / 2, f"{w_et[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if w_other[i] >= 6:
            ax2.text(i, w_lin[i] + w_et[i] + w_other[i] / 2, f"{w_other[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Beer\n(n=250, p≈n)", "DREAM\n(n=338, p≈n)", "UCI Wine\n(n=6497, n≫p)"], fontsize=8.8)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Learned Nested-CV Weight (%)")
    ax2.set_title("B. Adaptive Stacking Weights Across n/p Regimes")
    ax2.legend(frameon=False, fontsize=8.0, loc="upper center", ncol=3)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    # --- Panel C: LOGO / LOCO Group-Shift 90% Conformal Coverage ---
    sub90 = df10[df10["nominal"] == "90%"].copy()
    sch_map = [
        ("1. Standard Unweighted Conformal (i.i.d. cal.)", "Std i.i.d.", "#d62728"),
        ("2. Mahalanobis-Studentized Conformal (local shift)", "Mahal.-Scaled", "#ff7f0e"),
        ("3. Covariate-Shift Weighted Conformal (WCP, Tibshirani 2019)", "WCP (Cov. Shift)", "#9467bd"),
        ("4. Group-Exchangeable Conformal (GroupKFold shift cal.)", "Group-Exch.", "#2ca02c"),
        ("5. Combined: Group-Exchangeable + Mahalanobis-Scaled", "Group+Mahal.", "#1f77b4"),
    ]
    x3 = np.arange(2)
    w3 = 0.155
    ds10 = ["Belgian Beer LOGO (22 unseen styles)", "DREAM Olfaction LOCO (6 unseen classes)"]
    for idx_s, (sfull, sshort, col) in enumerate(sch_map):
        vals = [sub90.loc[(sub90["dataset"] == d) & (sub90["scheme"] == sfull), "sample_cov"].values[0] * 100 for d in ds10]
        ax3.bar(x3 + (idx_s - 2) * w3, vals, width=w3, color=col, edgecolor="black", lw=0.6, label=sshort)
        for i, v in enumerate(vals):
            ax3.text(i + (idx_s - 2) * w3, v + 0.7, f"{v:.1f}", ha="center", fontsize=6.9, fontweight="bold" if idx_s >= 3 else "normal")
    ax3.axhline(90.0, color="#111827", linestyle="--", lw=1.2, label="Nominal 90%")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(["Beer LOGO\n(22 Unseen Styles)", "DREAM LOCO\n(6 Unseen Classes)"], fontsize=8.8)
    ax3.set_ylim(75, 103.5)
    ax3.set_ylabel("Empirical Group-Shift Coverage (%)")
    ax3.set_title("C. Conformal Coverage Under Unseen-Group Shift")
    ax3.legend(frameon=False, fontsize=7.2, loc="upper center", ncol=3)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    p_png = os.path.join(FIG_DIR, "figS1_robustness_diagnostics.png")
    p_pdf = os.path.join(FIG_DIR, "figS1_robustness_diagnostics.pdf")
    fig.savefig(p_png, dpi=300)
    fig.savefig(p_pdf)
    shutil.copy2(p_pdf, os.path.join(MAN_FIG_DIR, "figS1_robustness_diagnostics.pdf"))
    plt.close(fig)
    print("Generated Fig S1:", p_png, p_pdf)


if __name__ == "__main__":
    main()
