"""
Generate Standalone High-Resolution Graphical Abstract (Reads Live Leak-Free Results)
=====================================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PROJECT_DIR, "results")
OUT_PNG = os.path.join(PROJECT_DIR, "manuscript", "graphical_abstract.png")
OUT_PDF = os.path.join(PROJECT_DIR, "figures", "graphical_abstract.pdf")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"]})


def main():
    with open(os.path.join(RES_DIR, "exp3_dual_graph_summary.json")) as f: b3 = json.load(f)
    with open(os.path.join(RES_DIR, "exp4_attribution_summary.json")) as f: b4 = json.load(f)
    with open(os.path.join(RES_DIR, "exp5_counterfactual_summary.json")) as f: b5 = json.load(f)
    with open(os.path.join(RES_DIR, "exp6_wine_summary.json")) as f: w6 = json.load(f)
    with open(os.path.join(RES_DIR, "exp7_dream_summary.json")) as f: d7 = json.load(f)

    b_ord = pd.DataFrame(b3["ordinal_calibration"]).query("backbone == 'Nested Adaptive Stacking'").set_index("calibration")
    d_ord = pd.DataFrame(d7["ordinal"]).query("backbone == 'Nested Adaptive Stacking'").set_index("calibration")
    w_ord = pd.DataFrame(w6["ordinal"]).query("backbone == 'Random Forest'").set_index("calibration")

    b_or = pd.DataFrame(b4["semisynthetic"]); d_or = pd.DataFrame(d7["oracle"]); w_or = pd.DataFrame(w6["oracle"])
    b_cf = pd.DataFrame(b5["pareto_table"])

    def get(df, col_m, kw, col_v):
        return float(df.loc[df[col_m].str.contains(kw, regex=False), col_v].values[0]) * 100

    fig = plt.figure(figsize=(13.5, 5.2), facecolor="white")
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")

    bg.text(0.50, 0.945, "Structure-Constrained Multi-Output Learning, Group-Adjusted Attribution & Defect-Constrained Sparse Editing",
            ha="center", va="center", fontsize=11.6, fontweight="bold", color="#0f172a")
    bg.text(0.50, 0.892, "Leak-Free Evaluation on Belgian Beer (n=250, p=225)  •  DREAM Olfaction (n=338, fold-local p≈202)  •  UCI Wine Quality (n=6,497, p=11)",
            ha="center", va="center", fontsize=9.0, color="#475569")

    cards = [
        (0.025, 0.06, 0.295, 0.78, "#eff6ff", "#1d4ed8", "1. Ordinal & Split-Conformal UQ", "Inner-OOF tail recall | ~90% marg. & joint cov."),
        (0.352, 0.06, 0.295, 0.78, "#f0fdf4", "#15803d", "2. Group-Adjusted Attribution", "Oracle FDR@3 cut via group adjustment"),
        (0.680, 0.06, 0.295, 0.78, "#fef2f2", "#b91c1c", "3. Sparse Guarded Editing (SMCE)", "Held-out LOSO + independent evaluator"),
    ]
    for (x, y, w, h, fc, ec, title, subtitle) in cards:
        bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018", facecolor=fc, edgecolor=ec, lw=1.6, zorder=1))
        bg.add_patch(FancyBboxPatch((x, y + h - 0.095), w, 0.095, boxstyle="round,pad=0.008,rounding_size=0.015", facecolor=ec, edgecolor=ec, lw=1.6, zorder=2))
        bg.text(x + w / 2, y + h - 0.048, title, ha="center", va="center", fontsize=10.3, fontweight="bold", color="white", zorder=3)
        bg.text(x + w / 2, y + 0.045, subtitle, ha="center", va="center", fontsize=8.3, fontweight="bold", color=ec, zorder=3)

    for xs, xe in [(0.326, 0.347), (0.653, 0.674)]:
        bg.add_patch(FancyArrowPatch((xs, 0.45), (xe, 0.45), arrowstyle="-|>,head_length=7,head_width=5", color="#334155", lw=2.2, zorder=5))

    # Mini-Plot 1: Tail Recall
    ax1 = fig.add_axes([0.065, 0.21, 0.235, 0.49]); ax1.set_facecolor("none")
    x1 = np.arange(3)
    v0 = [b_ord.loc["naive_direct", "recall_g5_or_6"] * 100, d_ord.loc["naive_direct", "recall_g5_or_6"] * 100, w_ord.loc["naive_round", "recall_low_3_4"] * 100]
    v1 = [b_ord.loc["quantile_calibrated", "recall_g5_or_6"] * 100, d_ord.loc["quantile_calibrated", "recall_g5_or_6"] * 100, w_ord.loc["quantile_calibrated", "recall_low_3_4"] * 100]
    ax1.bar(x1 - 0.18, v0, width=0.34, color="#94a3b8", label="Naive")
    ax1.bar(x1 + 0.18, v1, width=0.34, color="#1d4ed8", label="Inner-OOF Cal.")
    for i, v in enumerate(v1): ax1.text(i + 0.18, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color="#1d4ed8")
    ax1.set_xticks(x1); ax1.set_xticklabels(["Beer\nG5–6", "DREAM\nG5–6", "Wine\nG3–4"], fontsize=8.4)
    ax1.set_ylim(0, 44); ax1.set_ylabel("Rare Recall (%)", fontsize=8.4)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False); ax1.legend(frameon=False, fontsize=7.8, loc="upper right")

    # Mini-Plot 2: Oracle FDR@3
    ax2 = fig.add_axes([0.392, 0.21, 0.235, 0.49]); ax2.set_facecolor("none")
    x2 = np.arange(3)
    f0 = [get(b_or, "method", "Plain Ridge", "module_FDR@3"), get(d_or, "method", "Plain Ridge", "module_FDR@3"), get(w_or, "method", "Plain Ridge", "FDR@3")]
    f1 = [get(b_or, "method", "Proposed", "module_FDR@3"), get(d_or, "method", "Proposed", "module_FDR@3"), get(w_or, "method", "Proposed", "FDR@3")]
    ax2.bar(x2 - 0.18, f0, width=0.34, color="#ef4444", label="Plain Ridge")
    ax2.bar(x2 + 0.18, f1, width=0.34, color="#15803d", label="Group-Adj. Mod.")
    for i, v in enumerate(f1): ax2.text(i + 0.18, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color="#15803d")
    ax2.set_xticks(x2); ax2.set_xticklabels(["Beer", "DREAM", "Wine"], fontsize=8.4)
    ax2.set_ylim(0, 60); ax2.set_ylabel("Oracle FDR@3 (%)", fontsize=8.4)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False); ax2.legend(frameon=False, fontsize=7.8, loc="upper right")

    # Mini-Plot 3: Beer LOSO Independent Joint Top-1 + Safe at k=40
    ax3 = fig.add_axes([0.722, 0.21, 0.235, 0.49]); ax3.set_facecolor("none")
    x3 = np.arange(4)
    j_vals = [
        get(b_cf, "method", "Sparse Prototype (k=40)", "deliv_joint_indep_top1_safe"),
        get(b_cf, "method", "SMCE No Guard (k=40)", "deliv_joint_indep_top1_safe"),
        get(b_cf, "method", "SMCE Uniform Guard (k=40)", "deliv_joint_indep_top1_safe"),
        get(b_cf, "method", "Proposed SMCE Alg. 1 (k=40)", "deliv_joint_indep_top1_safe"),
    ]
    ax3.bar(x3, j_vals, width=0.56, color=["#94a3b8", "#f59e0b", "#0f766e", "#b91c1c"])
    for i, v in enumerate(j_vals): ax3.text(i, v + 2.5, f"{v:.1f}%", ha="center", fontsize=7.9, fontweight="bold" if i == 3 else "normal", color="#b91c1c" if i == 3 else "#334155")
    ax3.set_xticks(x3); ax3.set_xticklabels(["Proto", "No\nGuard", "Unif.", "SMCE\nAlg. 1"], fontsize=8.1)
    ax3.set_ylim(0, 108); ax3.set_ylabel("Deliv. Joint Top-1 (%)", fontsize=8.2)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    fig.savefig(OUT_PNG, dpi=300); fig.savefig(OUT_PDF); plt.close(fig)
    print("Generated live standalone Graphical Abstract:", OUT_PNG)


if __name__ == "__main__":
    main()
