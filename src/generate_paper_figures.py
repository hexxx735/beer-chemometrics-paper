"""
Generate Minimalist High-Clarity Publication Figures (Figs. 3, 4, 5, 6 in APIN Manuscript)
==========================================================================================
Reads 100% directly from the leak-free single-source-of-truth CSV/JSON results.
Clean sans-serif minimalist styling matching Springer Nature / Applied Intelligence print standards.
Outputs:
  figures/fig1_proxy_and_gate.{pdf,png}         -> APIN Fig3.pdf
  figures/fig2_dual_graph_and_ordinal.{pdf,png} -> APIN Fig4.pdf
  figures/fig3_oracle_and_deconfounding.{pdf,png} -> APIN Fig5.pdf
  figures/fig4_counterfactual_pareto.{pdf,png}  -> APIN Fig6.pdf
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
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MAN_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.8,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.6,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
})

BLUE = "#1d4ed8"
TEAL = "#0f766e"
RED = "#b91c1c"
AMBER = "#b45309"
SLATE = "#64748b"
DARK = "#0f172a"


def save_fig(fig, stem, apin_name):
    p_pdf = os.path.join(FIG_DIR, f"{stem}.pdf")
    p_png = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(p_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(p_pdf, os.path.join(MAN_FIG_DIR, f"{stem}.pdf"))
    if os.path.isdir(APIN_FLAT):
        shutil.copy2(p_pdf, os.path.join(APIN_FLAT, apin_name))


def make_fig1_proxy_and_gate():
    df1 = pd.read_csv(os.path.join(RES_DIR, "exp1_stale_hops_proxy.csv"))
    df2 = pd.read_csv(os.path.join(RES_DIR, "exp2_style_gate.csv"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 7.6), gridspec_kw={"height_ratios": [1.0, 1.15]})

    # Panel a: Dot-and-whisker stale_hops MAE
    sel = [
        ("XGB-L1 [hops_only, p=77]", "XGB-L1 (77 hops)"),
        ("XGB-L1 [full_225, p=225]", "XGB-L1 (225 features)"),
        ("Quantile-L1(a=0.05) [aging_only, p=24]", "Quantile-L1 (24 aging)"),
        ("Baseline: Training Median", "Training median"),
        ("L2 Ridge (alpha=1000) [full_225]", "L2 Ridge (225 features)"),
        ("RF-L1 [hops_only, p=77]", "RF-L1 (77 hops)"),
        ("Baseline: Training Mean", "Training mean"),
    ]
    sub = pd.DataFrame([df1[df1["model"] == k].iloc[0].to_dict() | {"lbl": l} for k, l in sel if (df1["model"] == k).any()])
    med_v = sub.loc[sub["lbl"] == "Training median", "mae_mean"].values[0]
    y = np.arange(len(sub))
    ax1.axvline(med_v, color="#94a3b8", ls="--", lw=1.1, zorder=1)
    for i, r in sub.iterrows():
        col = BLUE if "77 hops" in r["lbl"] and "XGB" in r["lbl"] else SLATE
        ax1.errorbar(r["mae_mean"], i, xerr=r["mae_std"], fmt="o", color=col, ecolor=col,
                     capsize=3, ms=6.0, lw=1.3, zorder=3)
        ax1.text(0.3125, i, f"{r['mae_mean']:.4f}", va="center", ha="left",
                 fontsize=8.8, fontweight="bold" if col == BLUE else "normal", color=DARK if col == BLUE else "#334155")
    ax1.set_yticks(y)
    ax1.set_yticklabels(sub["lbl"])
    ax1.invert_yaxis()
    ax1.set_xlim(0.266, 0.319)
    ax1.set_xlabel("Mean absolute error (mean ± SD across 5 repeats)")
    ax1.set_title("a   Stale-hops defect proxy error (5×5 CV)", loc="left", fontweight="bold")
    ax1.grid(True, axis="x", ls=":", alpha=0.45)

    # Panel b: Style Gate Accuracy vs ECE (bubble area = Split-Conformal LAC 90% set size)
    sel2 = [
        ("Hybrid: Flat Ensemble + Hierarchical", "Hybrid", BLUE, (-0.042, -1.8)),
        ("Ensemble: LDA + LogReg + SVC + ET", "Flat ensemble", TEAL, (0.014, 0.9)),
        ("Shrinkage-LDA [Yeo-Johnson]", "Shrinkage-LDA", SLATE, (-0.095, 1.55)),
        ("XGBoost (d=3)", "XGBoost", SLATE, (0.014, -0.3)),
        ("ExtraTrees (400)", "ExtraTrees", SLATE, (-0.025, -1.7)),
        ("PLS-DA (18) + Shrinkage-LDA", "PLS-DA + LDA", SLATE, (-0.075, 1.45)),
        ("LogisticRegression (C=0.3) [YJ+Modules]", "Logistic + mod.", SLATE, (0.015, -0.8)),
        ("Ridge Classifier (alpha=100)", "Ridge", SLATE, (-0.045, 1.5)),
    ]
    for k, lbl, col, (dx, dy) in sel2:
        m = df2[df2["model"] == k]
        if m.empty:
            continue
        r = m.iloc[0]
        acc = r["acc_mean"] * 100
        ece = r["ece"]
        sz = r["cp90_set_size"]
        is_hi = col != SLATE
        ax2.scatter(ece, acc, s=sz * 17, facecolor=col if is_hi else "white",
                    edgecolor=col, lw=1.6, alpha=0.88 if is_hi else 1.0, zorder=4 if is_hi else 3)
        ax2.text(ece + dx, acc + dy, f"{lbl} ({sz:.1f})", fontsize=8.4,
                 fontweight="bold" if lbl == "Hybrid" else "normal", color=DARK if is_hi else "#334155")
    ax2.set_xlim(0.03, 0.44)
    ax2.set_ylim(41.5, 57.0)
    ax2.set_xlabel("Expected calibration error (ECE ↓)")
    ax2.set_ylabel("Top-1 accuracy (% ↑)")
    ax2.set_title("b   22-style Beer gate calibration & exact split-conformal LAC set size", loc="left", fontweight="bold")
    ax2.grid(True, ls=":", alpha=0.45)

    plt.tight_layout(h_pad=2.0)
    save_fig(fig, "fig1_proxy_and_gate", "Fig3.pdf")


def make_fig2_dual_graph_and_ordinal():
    df3 = pd.read_csv(os.path.join(RES_DIR, "exp3_dual_graph_prediction.csv"))
    ord3 = pd.read_csv(os.path.join(RES_DIR, "exp3_ordinal_calibration.csv"))

    fig = plt.figure(figsize=(8.2, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax3 = fig.add_subplot(gs[1, :])

    order = [
        ("Nested Adaptive Stacking (DG, ET, RF)", "Nested stacking", BLUE),
        ("Fixed Blend: 0.35 DG + 0.45 ET + 0.20 RF", "Dual-graph blend", TEAL),
        ("ExtraTrees (250)", "ExtraTrees", SLATE),
        ("Random Forest (150)", "Random Forest", SLATE),
        ("Ablation: Target Graph G_Y only", "Target-graph G_Y", SLATE),
        ("Dual-Graph Linear (G_X + G_Y)", "Dual-graph linear", SLATE),
        ("Plain Ridge (lam0=1000)", "Plain Ridge", SLATE),
        ("PLS-R (12 comps)", "PLS-R (12)", SLATE),
    ]
    sub = pd.DataFrame([df3[df3["model"] == k].iloc[0].to_dict() | {"lbl": l, "col": c} for k, l, c in order if (df3["model"] == k).any()])
    y = np.arange(len(sub))
    for i, r in sub.iterrows():
        ax1.scatter(r["macro_mae"], i, color=r["col"], s=52, zorder=3)
        ax2.scatter(r["macro_spearman"], i, color=r["col"], s=52, zorder=3)
    ax1.set_yticks(y); ax1.set_yticklabels(sub["lbl"]); ax1.invert_yaxis()
    ax1.set_xlabel("Macro MAE ↓"); ax1.set_xlim(0.336, 0.370)
    ax1.set_title("a   Macro MAE (in-fold graphs)", loc="left", fontweight="bold")
    ax1.grid(True, axis="x", ls=":", alpha=0.45)

    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_xlabel("Macro Spearman ρ ↑"); ax2.set_xlim(0.380, 0.440)
    ax2.set_title("b   Macro Spearman ρ", loc="left", fontweight="bold")
    ax2.grid(True, axis="x", ls=":", alpha=0.45)

    # Panel c: Leak-free inner-OOF 7-grade ordinal calibration (Nested Adaptive Stacking)
    o = ord3[ord3["backbone"] == "Nested Adaptive Stacking"].set_index("calibration")
    metrics = [
        ("recall_g5_or_6", "Recall, grades 5–6"),
        ("recall_g5", "Recall, grade 5"),
        ("recall_g4", "Recall, grade 4"),
        ("macro_recall_7", "7-grade macro recall"),
        ("exact_hit", "Exact grade hit"),
        ("within1_hit", "Within one grade"),
    ]
    y3 = np.arange(len(metrics))
    for mode, lbl, col, mk, dy in [
        ("naive_direct", "Direct thresholds", SLATE, "o", -0.14),
        ("variance_calibrated", "Variance restoration (inner OOF)", AMBER, "^", 0.0),
        ("quantile_calibrated", "Quantile matching (inner OOF)", BLUE, "D", 0.14),
    ]:
        vals = [o.loc[mode, m] * 100 for m, _ in metrics]
        ax3.scatter(vals, y3 + dy, color=col, marker=mk, s=50, label=lbl, zorder=3)
    ax3.set_yticks(y3); ax3.set_yticklabels([l for _, l in metrics]); ax3.invert_yaxis()
    ax3.set_xlim(-2, 95)
    ax3.set_xlabel("Rate (% ↑)")
    ax3.set_title("c   Leak-free inner-OOF 7-grade ordinal calibration (Belgian Beer)", loc="left", fontweight="bold")
    ax3.legend(frameon=False, loc="upper right", ncol=1, fontsize=8.8)
    ax3.grid(True, axis="x", ls=":", alpha=0.45)

    save_fig(fig, "fig2_dual_graph_and_ordinal", "Fig4.pdf")


def make_fig3_oracle_and_deconfounding():
    sim_df = pd.read_csv(os.path.join(RES_DIR, "exp4_semisynthetic_oracle.csv"))
    drv_df = pd.read_csv(os.path.join(RES_DIR, "exp4_real_driver_taxonomy.csv"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 7.6), gridspec_kw={"height_ratios": [0.85, 1.35]})

    # Panel a: Horizontal bar chart of Semi-Synthetic Oracle Module FDR@3
    lbl_map = {
        "1. Marginal Spearman": "Marginal Spearman",
        "2. Plain Ridge (Baseline)": "Plain Ridge",
        "3. ExtraTrees Importance": "ExtraTrees importance",
        "4. Deconfounded Ridge (DML only)": "Group-adjusted Ridge",
        "5. Proposed: Deconfounded Graph-Grouped Stability": "Group-adjusted module score",
    }
    sim_df["lbl"] = sim_df["method"].map(lambda x: lbl_map.get(x, x))
    y = np.arange(len(sim_df))
    vals = sim_df["module_FDR@3"].values * 100
    cols = [BLUE if "module" in l else (TEAL if "adjusted Ridge" in l else "#94a3b8") for l in sim_df["lbl"]]
    ax1.barh(y, vals, height=0.58, color=cols, edgecolor="none", zorder=3)
    for i, v in enumerate(vals):
        ax1.text(v + 1.5, i, f"{v:.1f}%", va="center", ha="left", fontsize=9.0,
                 fontweight="bold" if cols[i] != "#94a3b8" else "normal", color=DARK)
    ax1.set_yticks(y); ax1.set_yticklabels(sim_df["lbl"]); ax1.invert_yaxis()
    ax1.set_xlim(0, 96)
    ax1.set_xlabel("Module FDR@3 (% ↓)")
    ax1.set_title("a   Semi-synthetic ground-truth oracle (30 trials, Beer covariance)", loc="left", fontweight="bold")
    ax1.grid(True, axis="x", ls=":", alpha=0.45)

    # Panel b: Penalty-matched raw vs group-adjusted half-sample stability (identical lam0=250, lamX=40)
    styles_cat = {
        "Group-Adjusted Stable Association": (BLUE, "o", "Stable in both"),
        "Raw-Only Group-Attenuated Marker": (RED, "^", "Raw fit only"),
        "Adjusted-Only Stable Association": (TEAL, "s", "Adjusted fit only"),
    }
    for cat, (col, mk, short_lbl) in styles_cat.items():
        sub = drv_df[drv_df["category"] == cat]
        if len(sub):
            ax2.scatter(sub["pi_raw_mod"], sub["pi_deconf_mod"], color=col, marker=mk, s=46,
                        alpha=0.85, label=f"{short_lbl} ({len(sub)})", zorder=4)
    ax2.axvline(0.60, color="#64748b", ls="--", lw=1.0)
    ax2.axhline(0.60, color="#64748b", ls="--", lw=1.0)

    # Annotate key examples cleanly in open left-side whitespace (zero collisions!)
    annots = [
        ("sweetness", "GFS", (0.40, 0.99)),
        ("X4vg", "X4VG", (0.40, 0.90)),
        ("metallic", "iron", (0.40, 0.81)),
        ("orange", "X1.alpha.terpineol", (0.40, 0.72)),
        ("dms", "color.EBC.", (0.40, 0.24)),
        ("lactic", "lactic_acid.mg.L.", (0.40, 0.14)),
    ]
    for s_tgt, cmpd, (tx, ty) in annots:
        m = drv_df[(drv_df["sensory"] == s_tgt) & (drv_df["rep_compound"] == cmpd)]
        if not m.empty:
            r = m.iloc[0]
            ax2.annotate(f"{s_tgt} ← {cmpd.replace('X1.alpha.', 'α-')}",
                         xy=(r["pi_raw_mod"], r["pi_deconf_mod"]),
                         xytext=(tx, ty),
                         fontsize=8.2, color="#1e293b",
                         arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.75))

    ax2.set_xlim(0.35, 1.05); ax2.set_ylim(-0.04, 1.06)
    ax2.set_xlabel("Raw graph-Ridge module stability π (λ₀=250, λ_X=40)")
    ax2.set_ylabel("Group-adjusted module stability π (λ₀=250, λ_X=40)")
    ax2.set_title("b   Penalty-matched observational stability (50 Beer sensory targets)", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="lower left", fontsize=8.8)
    ax2.grid(True, ls=":", alpha=0.45)

    plt.tight_layout(h_pad=2.0)
    save_fig(fig, "fig3_oracle_and_deconfounding", "Fig5.pdf")


def make_fig4_counterfactual_pareto():
    df5 = pd.read_csv(os.path.join(RES_DIR, "exp5_counterfactual_pareto.csv"))
    with open(os.path.join(RES_DIR, "exp5_counterfactual_summary.json")) as f:
        d5 = json.load(f)
    ci_map = d5["source_clustered_bootstrap_ci95"]

    fig = plt.figure(figsize=(8.6, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.05], hspace=0.42, wspace=0.25)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1], sharey=ax2)

    # Panel a: LOSO Independent-Evaluator Joint Top-1 + Stale Non-Increase vs Sparsity across methods
    budgets = [5, 10, 15, 25, 40]
    series = [
        ("6. Proposed SMCE Alg. 1", "Proposed SMCE (Alg. 1, selective + reset)", BLUE, "o", "-", 2.2),
        ("5. SMCE Uniform Guard", "SMCE (uniform hop guard)", TEAL, "s", "--", 1.7),
        ("4. SMCE No Guard", "SMCE (no defect guard)", RED, "^", ":", 1.7),
        ("3. Sparse Prototype", "Sparse prototype baseline", SLATE, "d", "-.", 1.5),
    ]
    for prefix, lbl, col, mk, ls, lw in series:
        xs, ys = [], []
        for k in budgets:
            m = df5[df5["method"] == f"{prefix} (k={k})"]
            if not m.empty:
                xs.append(m["mean_L0_edited"].values[0])
                ys.append(m["joint_indep_top1_safe"].values[0] * 100)
        ax1.plot(xs, ys, color=col, marker=mk, ls=ls, lw=lw, ms=6.2, label=lbl, zorder=4 if col == BLUE else 3)

    # Dense Copula reference point
    cop = df5[df5["method"].str.contains("Dense Gaussian Copula")].iloc[0]
    ax1.scatter([cop["mean_L0_edited"]], [cop["joint_indep_top1_safe"] * 100],
                color=DARK, marker="D", s=65, facecolor="white", lw=1.8,
                label=f"Dense Copula ({cop['mean_L0_edited']:.0f} edits, {cop['joint_indep_top1_safe']*100:.1f}%)", zorder=5)
    ax1.set_xscale("symlog", linthresh=5)
    ax1.set_xticks([5, 10, 15, 25, 40, 100, 225])
    ax1.set_xticklabels(["5", "10", "15", "25", "40", "100", "225"])
    ax1.set_ylim(-2, 106)
    ax1.set_xlabel("Mean number of modified chemical features ‖Δx‖₀ (held-out LOSO sources)")
    ax1.set_ylabel("Delivered indep. joint Top-1 + safe (% ↑)")
    ax1.set_title("a   Held-out LOSO Beer Pareto frontier under independent frozen tree-ensemble evaluator", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper left", fontsize=8.2, ncol=1)
    ax1.grid(True, ls=":", alpha=0.45)

    # Panels b & c: Matched-budget k=40 & Dense Copula comparison (Independent Top-1 vs Independent Stale Non-Inc & Joint Top-3 w/ 95% source CI)
    comp_rows = [
        ("6. Proposed SMCE Alg. 1 (k=40)", "SMCE Alg. 1 (k=40)", BLUE),
        ("5. SMCE Uniform Guard (k=40)", "SMCE Uniform (k=40)", TEAL),
        ("4. SMCE No Guard (k=40)", "SMCE No Guard (k=40)", RED),
        ("3. Sparse Prototype (k=40)", "Sparse Proto (k=40)", SLATE),
        ("1. Dense Gaussian Copula (k=225)", "Dense Copula (k=225)", DARK),
    ]
    y_c = np.arange(len(comp_rows))
    for i, (mkey, lbl, col) in enumerate(comp_rows):
        r = df5[df5["method"] == mkey].iloc[0]
        # Panel b: Independent Stale Non-Increase with 95% bootstrap CI over 11 sources
        val_s = r["indep_stale_noninc"] * 100
        lo_s, hi_s = ci_map[mkey]["indep_stale_noninc_ci95"]
        ax2.errorbar(val_s, i, xerr=[[val_s - lo_s * 100], [hi_s * 100 - val_s]], fmt="o",
                     color=col, ecolor=col, capsize=3, ms=6.2, lw=1.4, zorder=3)
        ax2.text(min(val_s + 2.5, 101.5), i - 0.24, f"{val_s:.1f}%", fontsize=8.0, color=col, fontweight="bold" if col == BLUE else "normal")

        # Panel c: Independent Joint Top-1 + Safe AND Optimizer Post-Reset Accept
        v_j1 = r["joint_indep_top1_safe"] * 100
        v_opt = r["opt_joint_accept_rate"] * 100
        ax3.scatter(v_j1, i - 0.12, color=col, marker="D", s=54, zorder=4, label="Delivered joint Top-1 + safe" if i == 0 else None)
        ax3.scatter(v_opt, i + 0.14, facecolor="white", edgecolor=col, marker="o", s=48, lw=1.5, zorder=3, label="Optimizer post-reset accept" if i == 0 else None)

    ax2.set_yticks(y_c); ax2.set_yticklabels([l for _, l, _ in comp_rows]); ax2.invert_yaxis()
    ax2.set_xlim(30, 108); ax2.set_xlabel("Independent RF-L1 stale non-increase (% ↑)")
    ax2.set_title("b   Guard transfer (95% CI, 11 sources)", loc="left", fontweight="bold")
    ax2.grid(True, axis="x", ls=":", alpha=0.45)

    plt.setp(ax3.get_yticklabels(), visible=False)
    ax3.set_xlim(25, 108); ax3.set_xlabel("Joint target + proxy pass rate (% ↑)")
    ax3.set_title("c   Joint target & proxy attainment (k=40)", loc="left", fontweight="bold")
    ax3.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.1)
    ax3.grid(True, axis="x", ls=":", alpha=0.45)

    save_fig(fig, "fig4_counterfactual_pareto", "Fig6.pdf")


def main():
    make_fig1_proxy_and_gate()
    make_fig2_dual_graph_and_ordinal()
    make_fig3_oracle_and_deconfounding()
    make_fig4_counterfactual_pareto()
    print("All minimalist primary figures (Fig3..Fig6) regenerated cleanly.")


if __name__ == "__main__":
    main()
