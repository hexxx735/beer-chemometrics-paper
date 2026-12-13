"""Draw a graphical abstract of the selective guard and held-out Beer results."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
INK = "#172835"
BLUE, TEAL, GRAY = "#215A94", "#12766D", "#698091"


def main():
    with (ROOT / "results" / "exp5_counterfactual_pareto.csv").open(newline="") as handle:
        rows = {row["method"]: row for row in csv.DictReader(handle)}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(10.4, 5.0), facecolor="white")
    fig.text(.055, .925, "Sparse counterfactual editing with a defect guard",
             fontsize=19, fontweight="bold", color=INK)
    fig.text(.055, .866, "Belgian Beer  ·  11 held-out source beers  ·  44 source–target requests",
             fontsize=11, color=GRAY)

    flow = fig.add_axes([.055, .23, .32, .55])
    flow.set_axis_off()
    for y, title, detail, tint in [
        (.72, "Propose a sparse edit", "Target gate, numerical caps and edit budget", "#E8F1FA"),
        (.39, "Check the defect proxy", "Reverse selected edits when the proxy rises", "#E5F3EF"),
        (.06, "Recheck and decide", "Deliver the candidate or abstain", "#F1F4F7"),
    ]:
        flow.add_patch(FancyBboxPatch((0, y), 1, .235, facecolor=tint, edgecolor="none",
                                     boxstyle="round,pad=0,rounding_size=.03"))
        flow.text(.05, y + .155, title, color=INK, fontweight="bold", fontsize=11)
        flow.text(.05, y + .065, detail, color=INK, fontsize=8.6)
    for y in (.67, .34):
        flow.annotate("", xy=(.5, y-.035), xytext=(.5, y+.042),
                      arrowprops={"arrowstyle": "-|>", "color": GRAY, "linewidth": 1.0})

    labels = ["Sparse prototype", "No guard", "Uniform damping", "Selective guard"]
    method_patterns = ["Sparse Prototype", "SMCE No Guard", "SMCE Uniform Guard", "Proposed SMCE Alg. 1"]
    for left, budget, rank, outcome in [
        (.48, 15, 3, "Top 3  ·  budget 15"), (.75, 40, 1, "Top 1  ·  budget 40"),
    ]:
        ax = fig.add_axes([left, .24, .195, .51])
        vals = [
            100 * float(next(row for name, row in rows.items()
                             if f"{pattern} (k={budget})" in name)[f"deliv_joint_indep_top{rank}_safe"])
            for pattern in method_patterns
        ]
        ypos = np.arange(len(vals))
        ax.barh(ypos, vals, height=.55, color=[GRAY, "#AAB9C4", "#51A898", BLUE])
        for y, value in zip(ypos, vals):
            ax.text(value + 2.0, y, f"{value:.1f}%", va="center", color=INK, fontsize=9.5)
        ax.set_yticks(ypos, labels if budget == 15 else [""] * len(vals))
        ax.tick_params(axis="y", length=0, labelsize=8.5)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.set_ylim(3.55, -.55)
        ax.set_xlim(0, 111)
        ax.set_title(outcome, color=INK, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 50, 100])
        ax.set_xlabel("Delivered joint attainment (%)", fontsize=8.6)
        ax.grid(axis="x", linewidth=.6, alpha=.38)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)

    fig.text(.055, .09, "Joint attainment requires target-style rank and non-increase in the frozen evaluator’s stale-hops proxy.",
             color=INK, fontsize=9.4)
    fig.text(.055, .051, "Abstentions count as failures. The edited profiles are computational candidates.",
             color=GRAY, fontsize=9.4)
    fig.savefig(ROOT / "manuscript" / "graphical_abstract.png", dpi=300)
    fig.savefig(ROOT / "figures" / "graphical_abstract.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
