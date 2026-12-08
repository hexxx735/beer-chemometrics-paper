"""
Generate Clean, Large-Font Framework Workflow Diagram (Fig. 1)
==============================================================
Minimalist publication layout (11-12 pt legible sans-serif fonts, zero clutter)
matching Applied Intelligence / Springer Nature print readability standards.
Outputs:
- figures/fig0_framework_architecture.pdf & .png
- manuscript/figures/fig0_framework_architecture.pdf
- manuscript/apin_submission/latex_flat/Fig1.pdf
"""

import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_DIR, "figures")
MAN_FIG_DIR = os.path.join(PROJECT_DIR, "manuscript", "figures")
APIN_FLAT = os.path.join(PROJECT_DIR, "manuscript", "apin_submission", "latex_flat")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MAN_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.default": "regular",
})


def draw_box(ax, x, y, w, h, title, lines, fc, ec, title_color="#0f172a", title_fs=11.0, body_fs=10.0):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2
    )
    ax.add_patch(box)
    if title:
        ax.text(x + 0.018, y + h - 0.042, title, ha="left", va="top",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + 0.018, y + h - 0.095, lines, ha="left", va="top",
                fontsize=body_fs, color="#1e293b", linespacing=1.42, zorder=4)
    else:
        ax.text(x + 0.018, y + h / 2, lines, ha="left", va="center",
                fontsize=body_fs, color="#1e293b", linespacing=1.45, zorder=4)


def draw_arrow(ax, p1, p2, color="#475569", lw=1.7, ls="-", rad=0.0):
    style = f"arc3,rad={rad}"
    arr = FancyArrowPatch(
        p1, p2, connectionstyle=style,
        arrowstyle="-|>,head_length=7.0,head_width=4.2",
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(11.2, 5.8), facecolor="white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Column Headers
    headers = [
        (0.145, "Inputs (Fold-Local / Held-Out)"),
        (0.515, "Three Coupled Modules"),
        (0.865, "Verified Outputs"),
    ]
    for cx, txt in headers:
        ax.text(cx, 0.955, txt, ha="center", va="center", fontsize=11.8, fontweight="bold", color="#0f172a")
        ax.plot([cx - 0.11, cx + 0.11], [0.922, 0.922], color="#cbd5e1", lw=1.4)

    # Row geometry (3 crisp horizontal tracks)
    rows = [
        # (y_bottom, height)
        (0.64, 0.235),  # Module 1
        (0.34, 0.235),  # Module 2
        (0.04, 0.235),  # Module 3
    ]

    # --- Row 1: Module 1 (Prediction, Ordinal & Split-Conformal UQ) ---
    y1, h1 = rows[0]
    draw_box(ax, 0.02, y1, 0.25, h1, None,
             "Chemical profiles $X$\nMulti-output sensory $Y$\nIn-fold graphs $(L_X, L_Y)$",
             fc="#f8fafc", ec="#94a3b8", body_fs=10.2)
    draw_box(ax, 0.33, y1, 0.37, h1, "Module 1: Multi-Output Prediction & UQ",
             "• Sylvester dual-graph + nested stacking\n• $L_1$ defect proxy & inner-OOF ordinal cuts\n• Exact split-conformal intervals (marg. & joint)",
             fc="#eff6ff", ec="#1d4ed8", title_color="#1d4ed8", title_fs=10.8, body_fs=9.7)
    draw_box(ax, 0.75, y1, 0.23, h1, None,
             "Point scores & ranks\nRare-tail ordinal grades\nMarginal & joint intervals",
             fc="#f8fafc", ec="#94a3b8", body_fs=10.0)
    draw_arrow(ax, (0.285, y1 + h1 / 2), (0.318, y1 + h1 / 2), color="#1d4ed8")
    draw_arrow(ax, (0.715, y1 + h1 / 2), (0.738, y1 + h1 / 2), color="#1d4ed8")

    # --- Row 2: Module 2 (Group-Adjusted Graph-Grouped Attribution) ---
    y2, h2 = rows[1]
    draw_box(ax, 0.02, y2, 0.25, h2, None,
             "Chemical profiles $X$\nResponse targets $Y$\nGroup labels $g$ (style/class)",
             fc="#f8fafc", ec="#94a3b8", body_fs=10.2)
    draw_box(ax, 0.33, y2, 0.37, h2, "Module 2: Group-Adjusted Attribution",
             "• Empirical-Bayes group residualization\n• Peak-normalized module scoring ($s_m$)\n• Complementary half-sample stability ($\\pi_m$)",
             fc="#f0fdf4", ec="#15803d", title_color="#15803d", title_fs=10.8, body_fs=9.7)
    draw_box(ax, 0.75, y2, 0.23, h2, None,
             "Oracle FDR@3 validation\nGroup-adjusted stable\nmodule associations",
             fc="#f8fafc", ec="#94a3b8", body_fs=10.0)
    draw_arrow(ax, (0.285, y2 + h2 / 2), (0.318, y2 + h2 / 2), color="#15803d")
    draw_arrow(ax, (0.715, y2 + h2 / 2), (0.738, y2 + h2 / 2), color="#15803d")

    # --- Row 3: Module 3 (Defect-Constrained Sparse Counterfactual Editing, SMCE) ---
    y3, h3 = rows[2]
    draw_box(ax, 0.02, y3, 0.25, h3, None,
             "Held-out source $x_0$\nTarget class & budget $k$\nHard chemical caps $u_d$",
             fc="#f8fafc", ec="#94a3b8", body_fs=10.2)
    draw_box(ax, 0.33, y3, 0.37, h3, "Module 3: Sparse Guarded Editing (SMCE)",
             "• Calibrated gate + LAC conformal sets\n• Bounded L-BFGS-B ($\\|\\Delta x\\|_0 \\leq k$, Mahal.)\n• Selective guard + explicit reset & abstain",
             fc="#fef2f2", ec="#b91c1c", title_color="#b91c1c", title_fs=10.8, body_fs=9.7)
    draw_box(ax, 0.75, y3, 0.23, h3, None,
             "Sparse candidates\nIndependent eval. check\nWet-lab test proposals",
             fc="#f8fafc", ec="#94a3b8", body_fs=10.0)
    draw_arrow(ax, (0.285, y3 + h3 / 2), (0.318, y3 + h3 / 2), color="#b91c1c")
    draw_arrow(ax, (0.715, y3 + h3 / 2), (0.738, y3 + h3 / 2), color="#b91c1c")

    # Subtle vertical coupling arrows showing Module 1 L1 proxy & Module 2 clusters feeding Module 3
    draw_arrow(ax, (0.515, y2 - 0.014), (0.515, y3 + h3 + 0.014), color="#64748b", lw=1.4, ls="--")
    ax.text(0.525, (y2 + y3 + h3) / 2, "co-expression modules", ha="left", va="center", fontsize=8.8, color="#475569", style="italic")

    draw_arrow(ax, (0.316, y1 + 0.025), (0.316, y3 + h3 - 0.025), color="#64748b", lw=1.4, ls="--", rad=0.16)
    ax.text(0.304, 0.607, "$L_1$ proxy", ha="right", va="center", fontsize=8.8, color="#475569", style="italic",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=6)

    out_pdf = os.path.join(FIG_DIR, "fig0_framework_architecture.pdf")
    out_png = os.path.join(FIG_DIR, "fig0_framework_architecture.png")
    plt.tight_layout(pad=0.2)
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    shutil.copy2(out_pdf, os.path.join(MAN_FIG_DIR, "fig0_framework_architecture.pdf"))
    if os.path.isdir(APIN_FLAT):
        shutil.copy2(out_pdf, os.path.join(APIN_FLAT, "Fig1.pdf"))
    print("Generated crisp large-font Fig. 1:", out_pdf)


if __name__ == "__main__":
    main()
