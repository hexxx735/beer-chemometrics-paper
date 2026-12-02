"""
Generate Dedicated Elsevier CILS-Compliant Graphical Abstract (Distinct from Fig. 1!)
=====================================================================================
Per Chemometrics and Intelligent Laboratory Systems Guide for Authors:
- Must be an ORIGINAL standalone image (NOT a copy of any figure inside the manuscript)
- Minimal text (~45-55 words total), visual-first pictorial storytelling
- Wide 5:2 aspect ratio (1500 x 600 px at 300 DPI)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PNG = os.path.join(PROJECT_DIR, "manuscript", "graphical_abstract.png")
OUT_PDF = os.path.join(PROJECT_DIR, "figures", "graphical_abstract_cils.pdf")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
})


def main():
    fig = plt.figure(figsize=(13.5, 5.2), facecolor="white")
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")

    # Subtle header bar
    bg.text(
        0.50, 0.945,
        "Structure-Constrained Prediction, Deconfounded Attribution & Safe Sparse Counterfactual Editing",
        ha="center", va="center", fontsize=12.4, fontweight="bold", color="#0f172a"
    )
    bg.text(
        0.50, 0.892,
        "Validated on Belgian Beer (n=250, p=225)  •  DREAM Olfaction (n=338, p=206)  •  UCI Wine Quality (n=6,497, p=11)",
        ha="center", va="center", fontsize=9.2, color="#475569"
    )

    # 3 Distinct Visual Pillar Cards framing embedded real mini-plots
    cards = [
        (0.025, 0.06, 0.295, 0.78, "#eff6ff", "#1d4ed8", "1. Ordinal & Conformal UQ", "6×–68× rare-tail recall | 90.0–90.2% cov."),
        (0.352, 0.06, 0.295, 0.78, "#f0fdf4", "#15803d", "2. Deconfounded Drivers", "Oracle FDR@3 slashed 33–46% → 1–9%"),
        (0.680, 0.06, 0.295, 0.78, "#fef2f2", "#b91c1c", "3. Sparse Safe Editing", "100% defect-safe | 82% fewer edits"),
    ]
    for (x, y, w, h, fc, ec, title, subtitle) in cards:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                             facecolor=fc, edgecolor=ec, lw=1.6, zorder=1)
        bg.add_patch(box)
        hdr = FancyBboxPatch((x, y + h - 0.095), w, 0.095, boxstyle="round,pad=0.008,rounding_size=0.015",
                             facecolor=ec, edgecolor=ec, lw=1.6, zorder=2)
        bg.add_patch(hdr)
        bg.text(x + w / 2, y + h - 0.048, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="white", zorder=3)
        bg.text(x + w / 2, y + 0.045, subtitle, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=ec, zorder=3)

    # Connecting flow arrows between pillars
    for x_start, x_end in [(0.326, 0.347), (0.653, 0.674)]:
        arr = FancyArrowPatch((x_start, 0.45), (x_end, 0.45),
                              arrowstyle="-|>,head_length=7,head_width=5",
                              color="#334155", lw=2.2, zorder=5)
        bg.add_patch(arr)

    # ---- Embedded Mini-Plot 1: Rare-Tail Recall Breakthrough ----
    ax1 = fig.add_axes([0.065, 0.21, 0.235, 0.49])
    ax1.set_facecolor("none")
    labels1 = ["Beer\nG5–6", "DREAM\nG5–6", "Wine\nG3–4"]
    x1 = np.arange(3)
    ax1.bar(x1 - 0.18, [2.0, 0.3, 4.9], width=0.34, color="#94a3b8", edgecolor="black", lw=0.6, label="Naive")
    ax1.bar(x1 + 0.18, [32.0, 21.6, 31.2], width=0.34, color="#1d4ed8", edgecolor="black", lw=0.6, label="Calibrated")
    for i, v in enumerate([32.0, 21.6, 31.2]):
        ax1.text(i + 0.18, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color="#1d4ed8")
    ax1.set_xticks(x1); ax1.set_xticklabels(labels1, fontsize=8.5)
    ax1.set_ylim(0, 42); ax1.set_ylabel("Rare Recall (%)", fontsize=8.5)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")

    # ---- Embedded Mini-Plot 2: Oracle FDR@3 Collapse ----
    ax2 = fig.add_axes([0.392, 0.21, 0.235, 0.49])
    ax2.set_facecolor("none")
    labels2 = ["Beer", "DREAM", "Wine"]
    x2 = np.arange(3)
    ax2.bar(x2 - 0.18, [36.7, 45.6, 33.3], width=0.34, color="#ef4444", edgecolor="black", lw=0.6, label="Plain Ridge")
    ax2.bar(x2 + 0.18, [4.4, 1.1, 8.9], width=0.34, color="#15803d", edgecolor="black", lw=0.6, label="DML Module")
    for i, v in enumerate([4.4, 1.1, 8.9]):
        ax2.text(i + 0.18, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color="#15803d")
    ax2.set_xticks(x2); ax2.set_xticklabels(labels2, fontsize=8.5)
    ax2.set_ylim(0, 58); ax2.set_ylabel("Oracle FDR@3 (%)", fontsize=8.5)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")

    # ---- Embedded Mini-Plot 3: Sparse vs Dense Editing (% Modified) ----
    ax3 = fig.add_axes([0.722, 0.21, 0.235, 0.49])
    ax3.set_facecolor("none")
    labels3 = ["Beer", "DREAM", "Wine"]
    x3 = np.arange(3)
    ax3.bar(x3 - 0.18, [93.3, 99.2, 97.1], width=0.34, color="#94a3b8", edgecolor="black", lw=0.6, label="Dense Copula")
    ax3.bar(x3 + 0.18, [17.3, 9.1, 44.5], width=0.34, color="#b91c1c", edgecolor="black", lw=0.6, label="SM-CSCE")
    for i, v in enumerate([17.3, 9.1, 44.5]):
        ax3.text(i + 0.18, v + 3.0, f"{v:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color="#b91c1c")
    ax3.set_xticks(x3); ax3.set_xticklabels(labels3, fontsize=8.5)
    ax3.set_ylim(0, 122); ax3.set_ylabel("Features Edited (%)", fontsize=8.5)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)
    ax3.legend(frameon=False, fontsize=8, loc="upper right")

    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print("Generated dedicated CILS Graphical Abstract:", OUT_PNG)


if __name__ == "__main__":
    main()
