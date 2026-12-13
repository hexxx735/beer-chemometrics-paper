"""Draw the three analysis paths using only the dependencies in the methods."""

from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 4.68
BLUE, TEAL, ORANGE = "#215A94", "#12766D", "#A95025"
INK, GRAY, GRID = "#172835", "#657483", "#D2DCE2"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "text.color": INK, "savefig.facecolor": "white"})



def main():
    fig = plt.figure(figsize=(WIDTH, 3.22))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 370), ylim=(0, 232))
    ax.set_axis_off()

    columns = [(7, 99), (125, 130), (273, 90)]
    headers = ["Inputs", "Analysis", "Outputs"]
    for (left, _width), header in zip(columns, headers):
        ax.text(left + 8, 213, header, va="center", fontsize=9.2, fontweight="bold")
    ax.add_collection(LineCollection([[(7, 203), (363, 203)]], colors=GRID, linewidths=0.8))

    rows = [
        (BLUE, "Prediction",
         ("Chemical profiles", "Sensory or quality", "scores"),
         ("Graph and tree models", "Grades and intervals"),
         ("Scores, grades", "and intervals")),
        (TEAL, "Attribution",
         ("Chemical profiles", "Response scores", "Group labels"),
         ("Group residualization", "Module stability"),
         ("Stable module", "associations")),
        (ORANGE, "Candidate editing",
         ("Source profile", "Target criterion", "Chemical bounds"),
         ("Sparse search with caps", "Defect check and reset"),
         ("Screened edits", "or abstention")),
    ]
    for bottom, (color, title, inputs, analysis, outputs) in zip((140, 72, 4), rows):
        for index, ((left, width), lines) in enumerate(zip(columns, (inputs, analysis, outputs))):
            box = FancyBboxPatch(
                (left, bottom), width, 55, boxstyle="round,pad=0,rounding_size=4",
                facecolor=(color + "11" if index == 1 else "#F4F7F8"),
                edgecolor=(color if index == 1 else GRID), linewidth=0.75,
            )
            ax.add_patch(box)
            if index == 1:
                ax.text(left + 7, bottom + 43, title, va="center", fontsize=8.1,
                        fontweight="bold", color=color)
                ax.text(left + 7, bottom + 22, "\n".join(lines),
                        va="center", fontsize=8.1, color=INK, linespacing=1.3)
            else:
                ax.text(left + 8, bottom + 27.5, "\n".join(lines),
                        va="center", fontsize=8.2, color=INK, linespacing=1.3)
        for (left, width), (right, _other_width) in zip(columns, columns[1:]):
            ax.add_patch(FancyArrowPatch(
                (left + width + 3, bottom + 27.5), (right - 3, bottom + 27.5),
                arrowstyle="-|>", mutation_scale=8, color=GRAY, linewidth=0.85,
                shrinkA=0, shrinkB=0,
            ))
    stem = "fig0_framework_architecture"
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    (ROOT / "manuscript" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=300)
    plt.close(fig)
    shutil.copyfile(out / f"{stem}.pdf", ROOT / "manuscript" / "figures" / f"{stem}.pdf")


if __name__ == "__main__":
    main()
