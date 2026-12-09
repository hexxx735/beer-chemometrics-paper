"""
Generate Clean Supplementary Figure S1 (3-Panel Robustness Diagnostics)
=======================================================================
Reads 100% live from exp8_nonlinear_oracle.csv, unified exp9_nested_stacking.json,
and exp10_logo_weighted_conformal.csv.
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
ESM_DIR = os.path.join(PROJECT_DIR, "manuscript", "apin_submission", "esm1")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.6,
    "axes.titlesize": 10.4,
    "axes.labelsize": 9.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main():
    df8 = pd.read_csv(os.path.join(RES_DIR, "exp8_nonlinear_oracle.csv"))
    with open(os.path.join(RES_DIR, "exp9_nested_stacking.json")) as f:
        d9 = json.load(f)
    df10 = pd.read_csv(os.path.join(RES_DIR, "exp10_logo_weighted_conformal.csv"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7))

    # Panel A: Nonlinear + Synergy Oracle FDR@3
    ds_order = ["Belgian Beer (n=250, p=225)", "DREAM Olfaction (n=338, p=206)", "UCI Wine Quality (n=800 sub, p=11)"]
    ds_short = ["Belgian Beer\n(p=225)", "DREAM\n(p=206)", "UCI Wine\n(p=11)"]
    m_order = [
        ("2. Plain Ridge (no deconf.)", "Plain Ridge", "#94a3b8"),
        ("3. Plain ExtraTrees (no deconf.)", "Plain ExtraTrees", "#f59e0b"),
        ("4. Deconfounded DML + ExtraTrees (nonlinear)", "Group-adj. ET", "#0f766e"),
        ("5. Deconfounded DML + Size-Norm Module (hybrid)", "Group-adj. Mod.", "#1d4ed8"),
    ]
    x1 = np.arange(3); w1 = 0.195
    for idx_m, (mfull, mshort, col) in enumerate(m_order):
        vals = [df8.loc[(df8["dataset"] == ds) & (df8["method"] == mfull), "module_FDR@3"].values[0] * 100 for ds in ds_order]
        ax1.bar(x1 + (idx_m - 1.5) * w1, vals, width=w1 * 0.92, color=col, edgecolor="none", label=mshort)
        for i, v in enumerate(vals):
            y_off = 1.4
            x_nudge = 0.0
            if idx_m == 2:
                y_off = 1.4
                x_nudge = -0.02
            elif idx_m == 3:
                y_off = 4.6 if v < 15.0 else 1.6
                x_nudge = 0.03
            ax1.text(i + (idx_m - 1.5) * w1 + x_nudge, v + y_off, f"{v:.1f}%", ha="center", fontsize=6.6, fontweight="bold" if idx_m >= 2 else "normal")
    ax1.set_xticks(x1); ax1.set_xticklabels(ds_short, fontsize=8.8)
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(0, 75); ax1.set_ylabel("Nonlinear Oracle FDR@3 (% ↓)")
    ax1.set_title("a   Nonlinear + synergy oracle (30 trials)", loc="left", fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax1.grid(True, axis="y", ls=":", alpha=0.4)

    # Panel B: Unified Nested-CV Adaptive Stacking Weights
    wb, wd, ww = d9["weights"]["beer"], d9["weights"]["dream"], d9["weights"]["wine"]
    w_lin = [wb["DG"] * 100, wd["DG"] * 100, 0.0]
    w_et = [wb["ET"] * 100, wd["ET"] * 100, ww["ET"] * 100]
    w_oth = [wb["RF"] * 100, wd["RF"] * 100, (ww["RF"] + ww["XGB"]) * 100]
    x2 = np.arange(3)
    ax2.bar(x2, w_lin, width=0.50, color="#1d4ed8", label="Dual-Graph")
    ax2.bar(x2, w_et, width=0.50, bottom=w_lin, color="#0f766e", label="ExtraTrees")
    ax2.bar(x2, w_oth, width=0.50, bottom=np.array(w_lin) + np.array(w_et), color="#94a3b8", label="RF / XGB")
    for i in range(3):
        if w_lin[i] >= 6: ax2.text(i, w_lin[i] / 2, f"{w_lin[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.6, fontweight="bold")
        if w_et[i] >= 6: ax2.text(i, w_lin[i] + w_et[i] / 2, f"{w_et[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.6, fontweight="bold")
        if w_oth[i] >= 6: ax2.text(i, w_lin[i] + w_et[i] + w_oth[i] / 2, f"{w_oth[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.6, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels(["Beer\n(n=250, p≈n)", "DREAM\n(n=338, p≈n)", "UCI Wine\n(n=6497, n≫p)"], fontsize=8.8)
    ax2.set_ylim(0, 118); ax2.set_ylabel("Learned Nested-CV Weight (%)")
    ax2.set_title("b   Adaptive stacking weights across regimes", loc="left", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.0, loc="upper center", ncol=3)
    ax2.grid(True, axis="y", ls=":", alpha=0.4)

    # Panel C: Unseen-Group Shift 90% Coverage (Marginal vs Simultaneous Joint for Group-Exch / Combined)
    sub90 = df10[df10["nominal"] == "90%"]
    sch_map = [
        ("1. Standard Unweighted Conformal (i.i.d. cal.)", "Std i.i.d.", "#94a3b8"),
        ("2. Mahalanobis-Studentized Conformal (local shift)", "Mahal.-Scaled", "#f59e0b"),
        ("3. Covariate-Shift Weighted Conformal (WCP, Tibshirani 2019)", "WCP", "#7c3aed"),
        ("4. Group-Exchangeable Conformal (GroupKFold shift cal.)", "Group-Exch.", "#0f766e"),
        ("5. Combined: Group-Exchangeable + Mahalanobis-Scaled", "Group+Mahal.", "#1d4ed8"),
    ]
    x3 = np.arange(2); w3 = 0.155
    ds10 = ["Belgian Beer LOGO (22 unseen styles)", "DREAM Olfaction LOCO (6 unseen classes)"]
    for idx_s, (sfull, sshort, col) in enumerate(sch_map):
        vals = [sub90.loc[(sub90["dataset"] == d) & (sub90["scheme"] == sfull), "sample_cov"].values[0] * 100 for d in ds10]
        ax3.bar(x3 + (idx_s - 2) * w3, vals, width=w3, color=col, label=sshort)
        for i, v in enumerate(vals):
            ax3.text(i + (idx_s - 2) * w3, v + 0.7, f"{v:.1f}", ha="center", fontsize=7.0, fontweight="bold" if idx_s >= 3 else "normal")
    ax3.axhline(90.0, color="#0f172a", ls="--", lw=1.2, label="Nominal 90%")
    ax3.set_xticks(x3); ax3.set_xticklabels(["Beer LOGO\n(22 unseen styles)", "DREAM LOCO\n(6 unseen classes)"], fontsize=8.8)
    ax3.set_xlim(-0.56, 1.56)
    ax3.set_ylim(75, 104); ax3.set_ylabel("Empirical per-target marginal coverage (%)")
    ax3.set_title("c   Unseen-group shift coverage (90% nominal)", loc="left", fontweight="bold")
    ax3.legend(frameon=False, fontsize=7.2, loc="upper center", ncol=3)
    ax3.grid(True, axis="y", ls=":", alpha=0.4)

    plt.tight_layout()
    p_png = os.path.join(FIG_DIR, "figS1_robustness_diagnostics.png")
    p_pdf = os.path.join(FIG_DIR, "figS1_robustness_diagnostics.pdf")
    fig.savefig(p_png, dpi=300, bbox_inches="tight")
    fig.savefig(p_pdf, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(p_pdf, os.path.join(MAN_FIG_DIR, "figS1_robustness_diagnostics.pdf"))
    if os.path.isdir(ESM_DIR):
        shutil.copy2(p_pdf, os.path.join(ESM_DIR, "FigS1.pdf"))
    print("Generated Fig S1:", p_pdf)


if __name__ == "__main__":
    main()
