"""
Generate Minimalist Cross-Dataset Master Figure (Fig. 2 in APIN Manuscript)
===========================================================================
Reads 100% live from leak-free unified results across Belgian Beer, DREAM Olfaction, and UCI Wine Quality.
Outputs:
  figures/fig5_cross_dataset_validation.{pdf,png}
  manuscript/figures/fig5_cross_dataset_validation.pdf
  manuscript/apin_submission/latex_flat/Fig2.pdf
  results/cross_dataset_master_table.csv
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
APIN_FLAT = os.path.join(PROJECT_DIR, "manuscript", "apin_submission", "latex_flat")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.6,
    "axes.titlesize": 10.4,
    "axes.labelsize": 9.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
})

BLUE = "#1d4ed8"
TEAL = "#0f766e"
RED = "#b91c1c"
SLATE = "#64748b"


def main():
    with open(os.path.join(RES_DIR, "exp3_dual_graph_summary.json")) as f: beer3 = json.load(f)
    with open(os.path.join(RES_DIR, "exp4_attribution_summary.json")) as f: beer4 = json.load(f)
    with open(os.path.join(RES_DIR, "exp5_counterfactual_summary.json")) as f: beer5 = json.load(f)
    with open(os.path.join(RES_DIR, "exp6_wine_summary.json")) as f: wine6 = json.load(f)
    with open(os.path.join(RES_DIR, "exp7_dream_summary.json")) as f: dream7 = json.load(f)

    def pick(df, sub, col):
        return float(df.loc[df["model" if "model" in df.columns else "method"].str.contains(sub, regex=False), col].values[0])

    b_cv = pd.DataFrame(beer3["cv5x5"])
    d_cv = pd.DataFrame(dream7["prediction"])
    w_cv = pd.DataFrame(wine6["prediction"])

    b_ord = pd.DataFrame(beer3["ordinal_calibration"])
    b_ord_s = b_ord[b_ord["backbone"] == "Nested Adaptive Stacking"].set_index("calibration")
    d_ord = pd.DataFrame(dream7["ordinal"])
    d_ord_s = d_ord[d_ord["backbone"] == "Nested Adaptive Stacking"].set_index("calibration")
    w_ord = pd.DataFrame(wine6["ordinal"])
    w_ord_rf = w_ord[w_ord["backbone"] == "Random Forest"].set_index("calibration")

    b_or = pd.DataFrame(beer4["semisynthetic"])
    d_or = pd.DataFrame(dream7["oracle"])
    w_or = pd.DataFrame(wine6["oracle"])

    b_cf = pd.DataFrame(beer5["pareto_table"])
    d_cf = pd.DataFrame(dream7["counterfactual"])
    w_cf = pd.DataFrame(wine6["counterfactual"])

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel a: Predictive Ranking (Macro Spearman across unified leak-free outer splits)
    ds_y = np.arange(3)
    ds_lbl = ["Beer", "DREAM", "Wine"]
    for lbl, vals, col, mk, dy in [
        ("Plain Ridge", [pick(b_cv, "Plain Ridge (lam0=1000)", "macro_spearman"), pick(d_cv, "Plain Ridge", "macro_spearman"), pick(w_cv, "Plain Ridge", "spearman")], SLATE, "o", -0.18),
        ("Random Forest", [pick(b_cv, "Random Forest", "macro_spearman"), pick(d_cv, "Multi-Output RF", "macro_spearman"), pick(w_cv, "Random Forest", "spearman")], RED, "s", -0.06),
        ("ExtraTrees", [pick(b_cv, "ExtraTrees", "macro_spearman"), pick(d_cv, "ExtraTrees", "macro_spearman"), pick(w_cv, "ExtraTrees", "spearman")], TEAL, "^", 0.06),
        ("Nested Stacking", [pick(b_cv, "Nested Adaptive Stacking", "macro_spearman"), pick(d_cv, "Nested Adaptive Stacking", "macro_spearman"), pick(w_cv, "Nested Adaptive Stacking", "spearman")], BLUE, "D", 0.18),
    ]:
        ax1.scatter(vals, ds_y + dy, color=col, marker=mk, s=46, label=lbl, zorder=3)
    ax1.set_yticks(ds_y); ax1.set_yticklabels(ds_lbl); ax1.set_ylim(2.75, -0.45)
    ax1.set_xlim(0.28, 0.80); ax1.set_xlabel("Spearman correlation ↑")
    ax1.set_title("a   Predictive ranking (unified splits)", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8.0, ncol=2)
    ax1.grid(True, axis="x", ls=":", alpha=0.45)

    # Panel b: Leak-Free Inner-OOF Ordinal Tail Recall Dumbbell
    tail_rows = [
        ("Beer G5–6", b_ord_s.loc["naive_direct", "recall_g5_or_6"] * 100, b_ord_s.loc["quantile_calibrated", "recall_g5_or_6"] * 100),
        ("DREAM G5–6", d_ord_s.loc["naive_direct", "recall_g5_or_6"] * 100, d_ord_s.loc["quantile_calibrated", "recall_g5_or_6"] * 100),
        ("Wine G3–4 (RF)", w_ord_rf.loc["naive_round", "recall_low_3_4"] * 100, w_ord_rf.loc["quantile_calibrated", "recall_low_3_4"] * 100),
        ("Wine G8 (RF)", w_ord_rf.loc["naive_round", "recall_g8"] * 100, w_ord_rf.loc["quantile_calibrated", "recall_g8"] * 100),
    ]
    yt = np.arange(len(tail_rows))
    for i, (lbl, v0, v1) in enumerate(tail_rows):
        ax2.plot([v0, v1], [i, i], color="#cbd5e1", lw=2.0, zorder=2)
    ax2.scatter([r[1] for r in tail_rows], yt, facecolor="white", edgecolor=SLATE, s=52, lw=1.5, label="Direct / Naive", zorder=3)
    ax2.scatter([r[2] for r in tail_rows], yt, color=BLUE, marker="D", s=50, label="Quantile-matched (inner OOF)", zorder=4)
    ax2.set_yticks(yt); ax2.set_yticklabels([r[0] for r in tail_rows]); ax2.set_ylim(3.6, -0.45)
    ax2.set_xlim(-2, 46); ax2.set_xlabel("Tail recall (% ↑)")
    ax2.set_title("b   Leak-free inner-OOF ordinal tails", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8.0, ncol=2)
    ax2.grid(True, axis="x", ls=":", alpha=0.45)

    # Panel c: Semi-Synthetic Oracle FDR@3 (all 3 datasets including Wine Module Selector!)
    for lbl, vals, col, mk, dy in [
        ("Plain Ridge", [pick(b_or, "Plain Ridge", "module_FDR@3") * 100, pick(d_or, "Plain Ridge", "module_FDR@3") * 100, pick(w_or, "Plain Ridge", "FDR@3") * 100], SLATE, "o", -0.14),
        ("Group-adj. Ridge", [pick(b_or, "Deconfounded Ridge", "module_FDR@3") * 100, pick(d_or, "Group-Adjusted Ridge", "module_FDR@3") * 100, pick(w_or, "Group-Adjusted Ridge", "FDR@3") * 100], TEAL, "^", 0.0),
        ("Group-adj. Module", [pick(b_or, "Proposed", "module_FDR@3") * 100, pick(d_or, "Proposed", "module_FDR@3") * 100, pick(w_or, "Proposed", "FDR@3") * 100], BLUE, "D", 0.14),
    ]:
        ax3.scatter(vals, ds_y + dy, color=col, marker=mk, s=48, label=lbl, zorder=3)
    ax3.set_yticks(ds_y); ax3.set_yticklabels(ds_lbl); ax3.set_ylim(2.6, -0.45)
    ax3.set_xlim(-2, 52); ax3.set_xlabel("Oracle FDR@3 (% ↓)")
    ax3.set_title("c   Semi-synthetic oracle attribution", loc="left", fontweight="bold")
    ax3.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8.0, ncol=2)
    ax3.grid(True, axis="x", ls=":", alpha=0.45)

    # Panel d: Held-Out Edit Sparsity (% of features modified)
    d_p_cf = float(dream7.get("p_cf_fold_stats", {}).get("mean", dream7.get("p_descriptors", 206)))
    sp_rows = [
        ("Beer (k=40)", pick(b_cf, "Dense Gaussian Copula", "mean_L0_edited") / 225 * 100, pick(b_cf, "Proposed SMCE Alg. 1 (k=40)", "mean_L0_edited") / 225 * 100),
        ("DREAM (k=40)", pick(d_cf, "Dense Gaussian Copula", "mean_L0_edited") / d_p_cf * 100, pick(d_cf, "Proposed SMCE Alg. 1 (k=40)", "mean_L0_edited") / d_p_cf * 100),
        ("Wine (k=5)", pick(w_cf, "Dense Gaussian Copula", "mean_L0_edited") / 11 * 100, pick(w_cf, "Proposed SMCE (k=5)", "mean_L0_edited") / 11 * 100),
    ]
    ys = np.arange(len(sp_rows))
    for i, (lbl, v_cop, v_sm) in enumerate(sp_rows):
        ax4.plot([v_sm, v_cop], [i, i], color="#cbd5e1", lw=2.0, zorder=2)
    ax4.scatter([r[1] for r in sp_rows], ys, facecolor="white", edgecolor=SLATE, s=54, lw=1.5, label="Dense Copula", zorder=3)
    ax4.scatter([r[2] for r in sp_rows], ys, color=BLUE, marker="D", s=50, label="Proposed SMCE", zorder=4)
    ax4.set_yticks(ys); ax4.set_yticklabels([r[0] for r in sp_rows]); ax4.set_ylim(2.6, -0.45)
    ax4.set_xlim(0, 108); ax4.set_xlabel("Features edited (% ↓)")
    ax4.set_title("d   Held-out-source edit sparsity", loc="left", fontweight="bold")
    ax4.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8.0, ncol=2)
    ax4.grid(True, axis="x", ls=":", alpha=0.45)

    plt.tight_layout(h_pad=3.2, w_pad=1.8)
    p_pdf = os.path.join(FIG_DIR, "fig5_cross_dataset_validation.pdf")
    p_png = os.path.join(FIG_DIR, "fig5_cross_dataset_validation.png")
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(p_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(p_pdf, os.path.join(MAN_FIG_DIR, "fig5_cross_dataset_validation.pdf"))
    if os.path.isdir(APIN_FLAT):
        shutil.copy2(p_pdf, os.path.join(APIN_FLAT, "Fig2.pdf"))

    # Also regenerate live cross_dataset_master_table.csv from the exact same zero-leakage JSONs!
    master_rows = [
        {
            "benchmark": "Belgian Beer",
            "n": 250, "p": "225", "q": 50,
            "et_spearman": round(pick(b_cv, "ExtraTrees", "macro_spearman"), 4),
            "stack_spearman": round(pick(b_cv, "Nested Adaptive Stacking", "macro_spearman"), 4),
            "tail_recall_before": round(float(b_ord_s.loc["naive_direct", "recall_g5_or_6"]), 4),
            "tail_recall_after": round(float(b_ord_s.loc["quantile_calibrated", "recall_g5_or_6"]), 4),
            "oracle_fdr3_ridge": round(pick(b_or, "Plain Ridge", "module_FDR@3"), 4),
            "oracle_fdr3_proposed": round(pick(b_or, "Proposed", "module_FDR@3"), 4),
            "copula_edits_pct": round(sp_rows[0][1], 2),
            "smce_edits_pct": round(sp_rows[0][2], 2),
            "smce_delivered_joint_primary": round(pick(b_cf, "Proposed SMCE Alg. 1 (k=40)", "deliv_joint_indep_top1_safe"), 4),
            "smce_delivered_joint_secondary": round(pick(b_cf, "Proposed SMCE Alg. 1 (k=40)", "deliv_joint_indep_top3_safe"), 4),
        },
        {
            "benchmark": "DREAM Olfaction",
            "n": 338, "p": f"~{d_p_cf:.0f} (fold-local)", "q": 21,
            "et_spearman": round(pick(d_cv, "ExtraTrees", "macro_spearman"), 4),
            "stack_spearman": round(pick(d_cv, "Nested Adaptive Stacking", "macro_spearman"), 4),
            "tail_recall_before": round(float(d_ord_s.loc["naive_direct", "recall_g5_or_6"]), 4),
            "tail_recall_after": round(float(d_ord_s.loc["quantile_calibrated", "recall_g5_or_6"]), 4),
            "oracle_fdr3_ridge": round(pick(d_or, "Plain Ridge", "module_FDR@3"), 4),
            "oracle_fdr3_proposed": round(pick(d_or, "Proposed", "module_FDR@3"), 4),
            "copula_edits_pct": round(sp_rows[1][1], 2),
            "smce_edits_pct": round(sp_rows[1][2], 2),
            "smce_delivered_joint_primary": round(pick(d_cf, "Proposed SMCE Alg. 1 (k=40)", "deliv_joint_p05_safe"), 4),
            "smce_delivered_joint_secondary": round(pick(d_cf, "Proposed SMCE Alg. 1 (k=40)", "deliv_joint_v55_safe"), 4),
        },
        {
            "benchmark": "UCI Wine Quality",
            "n": 6497, "p": "11", "q": 1,
            "et_spearman": round(pick(w_cv, "ExtraTrees", "spearman"), 4),
            "stack_spearman": round(pick(w_cv, "Nested Adaptive Stacking", "spearman"), 4),
            "tail_recall_before": round(float(w_ord_rf.loc["naive_round", "recall_low_3_4"]), 4),
            "tail_recall_after": round(float(w_ord_rf.loc["quantile_calibrated", "recall_low_3_4"]), 4),
            "oracle_fdr3_ridge": round(pick(w_or, "Plain Ridge", "FDR@3"), 4),
            "oracle_fdr3_proposed": round(pick(w_or, "Proposed", "FDR@3"), 4),
            "copula_edits_pct": round(sp_rows[2][1], 2),
            "smce_edits_pct": round(sp_rows[2][2], 2),
            "smce_delivered_joint_primary": round(pick(w_cf, "Proposed SMCE (k=5)", "deliv_joint_indep_success"), 4),
            "smce_delivered_joint_secondary": round(pick(w_cf, "Proposed SMCE (k=7)", "deliv_joint_indep_success"), 4),
        },
    ]
    pd.DataFrame(master_rows).to_csv(os.path.join(RES_DIR, "cross_dataset_master_table.csv"), index=False)
    print("Generated crisp minimalist Fig. 2 and live cross_dataset_master_table.csv:", p_pdf)


if __name__ == "__main__":
    main()
