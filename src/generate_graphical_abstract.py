"""
Generate Publication-Grade Framework Architecture & Graphical Abstract (Vector PDF + 300 DPI PNG)
=================================================================================================
Zero-overlap orthogonal routing + proper mathtext typography.
Outputs:
- figures/fig0_framework_architecture.pdf & .png
- manuscript/figures/fig0_framework_architecture.pdf
- manuscript/graphical_abstract.png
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
MAN_DIR = os.path.join(PROJECT_DIR, "manuscript")
os.makedirs(MAN_FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.default": "regular",
})


def draw_card(ax, x, y, w, h, title, body, fc, ec, title_fc, title_fs=9.0, body_fs=7.6, th=0.068):
    card = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2
    )
    ax.add_patch(card)
    header = FancyBboxPatch(
        (x, y + h - th), w, th, boxstyle="round,pad=0.008,rounding_size=0.013",
        facecolor=title_fc, edgecolor=ec, linewidth=1.35, zorder=3
    )
    ax.add_patch(header)
    ax.text(x + w / 2, y + h - th / 2, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color="white", zorder=4)
    ax.text(x + w / 2, y + (h - th) / 2, body, ha="center", va="center",
            fontsize=body_fs, color="#1e293b", linespacing=1.42, zorder=4)


def draw_poly_arrow(ax, pts, color="#334155", ls="-", lw=1.6):
    """Draw clean orthogonal polyline with arrowhead on final segment."""
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    p1, p2 = pts[-2], pts[-1]
    arr = FancyArrowPatch(
        p1, p2, arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)


def build_architecture(out_pdf, out_png):
    fig, ax = plt.subplots(figsize=(14.4, 6.6))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Title Banner
    ax.text(
        0.50, 0.968,
        "Unified Structure-Constrained Prediction, Deconfounded Attribution & Conformal-Safe Counterfactual Editing",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0f172a"
    )

    # ---- Column 1: Inputs (x: 0.015 .. 0.195) ----
    draw_card(
        ax, 0.015, 0.635, 0.180, 0.245,
        "Chemical Profiles (X)",
        "High-dim small-n spectra\n($p \\approx n$, missing values)\n• Beer ($250 \\times 225$)\n• DREAM ($338 \\times 206$)\n• Wine ($6497 \\times 11$)",
        fc="#f8fafc", ec="#1e3a8a", title_fc="#1e3a8a", title_fs=8.9, body_fs=7.6
    )
    draw_card(
        ax, 0.015, 0.355, 0.180, 0.240,
        "Structural Graphs",
        "• Feature graph $G_X$ ($L_X$)\n  Co-expression clusters\n• Sensory graph $G_Y$ ($L_Y$)\n  Correlated targets ($q$)\n• Group confounder $g$",
        fc="#f0fdfa", ec="#0f766e", title_fc="#0f766e", title_fs=8.9, body_fs=7.6
    )
    draw_card(
        ax, 0.015, 0.085, 0.180, 0.230,
        "Domain Safety Priors",
        "• Origin feature subsets\n  (e.g., 77 Hop features)\n• Off-flavor ceilings $\\tau_k$\n• Commercial support\n  $[q_{0.02},\\, q_{0.98}]$",
        fc="#fffbeb", ec="#b45309", title_fc="#b45309", title_fs=8.9, body_fs=7.6
    )

    # ---- Column 2: Module 1 (top) & Module 2 (bottom) (x: 0.235 .. 0.475) ----
    draw_card(
        ax, 0.235, 0.515, 0.240, 0.365,
        "Module 1: Prediction & Calibration",
        "1. Dual-Graph Sylvester Solver\n   $(X^\\top X + \\lambda_0 I + \\lambda_X L_X)W + W(\\lambda_Y L_Y) = X^\\top Y$\n   + ExtraTrees / RF Hybrid\n2. Skewness-Aware $L_1$ Defect Proxy\n   Domain-filtered XGB-$L_1$\n3. Fold-Calibrated Quantile Cutpoints\n   Rescues rare tails ($6\\times$–$68\\times$)\n4. Cross-Conformal UQ (90.0–90.2%)",
        fc="#eff6ff", ec="#1d4ed8", title_fc="#1d4ed8", title_fs=8.9, body_fs=7.45
    )
    draw_card(
        ax, 0.235, 0.085, 0.240, 0.390,
        "Module 2: Deconfounded Attribution",
        "1. Empirical-Bayes FWL / DML\n   Removes style/class confounding\n   with minority shrinkage $\\gamma_g$\n2. Size-Normalized Module Score\n   $s_m = \\mathrm{max}_{j \\in C_m} |\\hat{w}_j|$\n   (eliminates $\\sqrt{|C_m|}$ cluster bias)\n3. Complementary Stability Selection\n   Direct Drivers vs. Confounders\n   $\\rightarrow$ Oracle FDR@3: 1.1%–8.9%",
        fc="#f0fdf4", ec="#15803d", title_fc="#15803d", title_fs=8.9, body_fs=7.45
    )

    # ---- Column 3: Module 3 (x: 0.545 .. 0.785) ----
    draw_card(
        ax, 0.545, 0.085, 0.240, 0.795,
        "Module 3: Calibrated Gate & SM-CSCE",
        "A. Calibrated Discriminant Gate\n• Yeo–Johnson Shrinkage-LDA\n• LogReg + 17 Module Features\n• Hierarchical + ExtraTrees Blend\n• LAC Conformal Sets (ECE = 0.074)\n\n"
        "B. Sparse Manifold Optimization\n• Top-$k$ actionable leverage support\n  $\\|\\Delta x\\|_0 \\leq k$ ($k \\ll p$)\n• Bounded L-BFGS-B in YJ space\n• Ledoit–Wolf Mahalanobis penalty\n• Exact hard chemical bounds $u_d$\n\n"
        "C. Selective Coordinate-Wise Guard\n• Leave-one-out marginal impact\n• Damps only defect-driving hops\n• Preserves fresh target terpenes",
        fc="#fef2f2", ec="#b91c1c", title_fc="#b91c1c", title_fs=8.9, body_fs=7.55
    )

    # ---- Column 4: Verified Outputs (x: 0.828 .. 0.985) ----
    draw_card(
        ax, 0.828, 0.635, 0.157, 0.245,
        "Calibrated UQ",
        "• Exact 90% cov.\n• Narrowest width\n• Rare-grade recall:\n  Beer 2%$\\to$32%\n  DREAM 0.3%$\\to$22%\n  Wine 5%$\\to$31%",
        fc="#f8fafc", ec="#1d4ed8", title_fc="#1e40af", title_fs=8.6, body_fs=7.45
    )
    draw_card(
        ax, 0.828, 0.355, 0.157, 0.240,
        "Safe Sparse Edits",
        "• 90%–100% transfer\n• 100% defect-safe\n• 0 hard violations\n• 55%–91% fewer\n  edited variables\n• Yeast pathway fit",
        fc="#f8fafc", ec="#b91c1c", title_fc="#991b1b", title_fs=8.6, body_fs=7.45
    )
    draw_card(
        ax, 0.828, 0.085, 0.157, 0.230,
        "Direct Drivers",
        "• Beer: GFS, X4VG,\n  iron, $\\alpha$-terpineol\n• Wine: unmasks\n  free $\\mathrm{SO}_2$ vs total\n• Cuts FDR by\n  73%–98%",
        fc="#f8fafc", ec="#15803d", title_fc="#166534", title_fs=8.6, body_fs=7.45
    )

    # ---- Clean Zero-Crossing Orthogonal Routing ----
    # Col 1 -> Col 2 (clean vertical bus at x=0.214)
    draw_poly_arrow(ax, [(0.203, 0.76), (0.227, 0.76)], color="#1e3a8a")
    draw_poly_arrow(ax, [(0.203, 0.68), (0.214, 0.68), (0.214, 0.42), (0.227, 0.42)], color="#1e3a8a", ls="--")
    draw_poly_arrow(ax, [(0.203, 0.52), (0.219, 0.52), (0.219, 0.62), (0.227, 0.62)], color="#0f766e")
    draw_poly_arrow(ax, [(0.203, 0.45), (0.219, 0.45), (0.219, 0.32), (0.227, 0.32)], color="#0f766e")
    draw_poly_arrow(ax, [(0.203, 0.24), (0.223, 0.24), (0.223, 0.55), (0.227, 0.55)], color="#b45309")

    # Domain Safety Priors -> Module 3 along dedicated bottom rail (y=0.042, ZERO box crossing!)
    draw_poly_arrow(ax, [(0.105, 0.077), (0.105, 0.042), (0.615, 0.042), (0.615, 0.077)], color="#b45309")
    ax.text(0.360, 0.022, "Hard chemical bounds $u_d$ & empirical support $[q_{0.02},\\, q_{0.98}]$",
            ha="center", va="center", fontsize=7.6, style="italic", color="#92400e")

    # Module 1 -> Module 3 (straight bridge with clean label)
    draw_poly_arrow(ax, [(0.483, 0.69), (0.537, 0.69)], color="#1d4ed8")
    ax.text(0.510, 0.745, "$L_1$ proxy\n+ UQ", ha="center", va="center", fontsize=7.4, color="#1d4ed8", fontweight="bold")

    # Module 2 -> Module 3 (straight bridge with clean label)
    draw_poly_arrow(ax, [(0.483, 0.29), (0.537, 0.29)], color="#15803d")
    ax.text(0.510, 0.345, "Modules\n+ priors", ha="center", va="center", fontsize=7.4, color="#15803d", fontweight="bold")

    # Module 1 -> Calibrated UQ along dedicated top rail (y=0.916, ZERO box crossing!)
    draw_poly_arrow(ax, [(0.355, 0.888), (0.355, 0.918), (0.906, 0.918), (0.906, 0.888)], color="#1d4ed8", ls="--")

    # Module 3 -> Safe Sparse Edits (straight bridge)
    draw_poly_arrow(ax, [(0.793, 0.475), (0.820, 0.475)], color="#b91c1c")

    # Module 2 -> Direct Drivers along dedicated lower-right rail (y=0.018? No, y=0.042 ends at x=0.615, use y=0.020 or y=0.058!)
    # Put M2 -> Direct Drivers cleanly at y=0.060? No, bottom of M3 is 0.085, so y=0.062 is completely open white space!
    draw_poly_arrow(ax, [(0.355, 0.077), (0.355, 0.060), (0.906, 0.060), (0.906, 0.077)], color="#15803d", ls="--")

    plt.tight_layout(pad=0.25)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    p_pdf = os.path.join(FIG_DIR, "fig0_framework_architecture.pdf")
    p_png = os.path.join(FIG_DIR, "fig0_framework_architecture.png")
    build_architecture(p_pdf, p_png)
    shutil.copy2(p_pdf, os.path.join(MAN_FIG_DIR, "fig0_framework_architecture.pdf"))
    shutil.copy2(p_png, os.path.join(MAN_DIR, "graphical_abstract.png"))
    print("Regenerated clean Graphical Abstract / Fig 0!")
