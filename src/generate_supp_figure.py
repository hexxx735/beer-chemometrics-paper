"""Draw Supplementary Fig. S1 from the saved Exp8, Exp9 and Exp10 results."""

import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[1]
RES_DIR = PROJECT_DIR / "results"
FIG_DIR = PROJECT_DIR / "figures"
MAN_FIG_DIR = PROJECT_DIR / "manuscript" / "figures"
ESM_DIR = PROJECT_DIR / "manuscript" / "apin_submission" / "esm1"

INK = "#24324a"
GRID = "#d9dfe8"
BLUE = "#256da3"
TEAL = "#277c70"
GOLD = "#bd6725"
GRAY = "#516071"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.labelsize": 8.4,
    "axes.edgecolor": "#8893a2",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "legend.fontsize": 8.1,
    "pdf.fonttype": 42,
})


def plot_oracle(ax, results):
    datasets = [
        "Belgian Beer (n=250, p=225)",
        "DREAM Olfaction (n=338, p=206)",
        "UCI Wine Quality (n=800 sub, p=11)",
    ]
    methods = [
        ("2. Plain Ridge (no deconf.)", "Ridge", GRAY),
        ("3. Plain ExtraTrees (no deconf.)", "ET", GOLD),
        ("4. Deconfounded DML + ExtraTrees (nonlinear)", "Adjusted ET", TEAL),
        ("5. Deconfounded DML + Size-Norm Module (hybrid)", "Adjusted peak", BLUE),
    ]
    n = len(methods)
    width = 0.212
    values = results.set_index(["dataset", "method"])["module_FDR@3"]
    x = np.arange(len(datasets))
    for i, (method, name, color) in enumerate(methods):
        centers = x + (i - (n - 1) / 2) * width
        heights = [100 * values.loc[(ds, method)] for ds in datasets]
        ax.bar(centers, heights, width=0.79 * width, color=color, label=name)
        for pos, height in zip(centers, heights):
            ax.annotate(f"{height:.1f}", (pos, height), xytext=((-1.5 if i % 2 == 0 else 1.5), 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.0)
    ax.set(xlim=(-0.53, 2.53), ylim=(0, 83), yticks=[0, 30, 60], ylabel="FDR@3 (%)")
    ax.set_xticks(x, ["Beer", "DREAM", "Wine"])
    ax.legend(loc="upper center", ncol=4, frameon=False, columnspacing=0.85,
              handlelength=0.9, handletextpad=0.4, borderaxespad=0.2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.55)


def plot_weights(ax, results):
    order = ["beer", "dream", "wine"]
    names = ["Beer", "DREAM", "Wine"]
    models = [("DG", "Dual graph", GRAY), ("ET", "ExtraTrees", TEAL),
              ("RF", "Random forest", BLUE), ("XGB", "XGBoost", GOLD)]
    y = np.arange(len(order))
    left = np.zeros_like(y, dtype=float)
    for key, label, color in models:
        widths = np.array([100 * results[dataset].get(key, 0) for dataset in order])
        ax.barh(y, widths, left=left, height=0.6, color=color, label=label)
        for pos, origin, width in zip(y, left, widths):
            if width >= 6:
                ax.text(origin + width / 2, pos, f"{width:.1f}", color="white",
                        ha="center", va="center", fontsize=8.0, fontweight="bold")
        left += widths
    np.testing.assert_allclose(left, 100.0)
    ax.set_yticks(y, names)
    ax.set(xlim=(0, 100), xticks=np.arange(0, 101, 25), ylim=(2.5, -0.58),
           xlabel="Mean learned weight (%)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.55)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.0), ncol=4, frameon=False,
              columnspacing=0.75, handletextpad=0.4, handlelength=0.9, borderaxespad=0.15)


def plot_joint_coverage(ax, results):
    methods = [
        ("row_oof", "Row OOF"),
        ("mahal_row_oof", "Mahalanobis row OOF"),
        ("weighted_row_oof", "Weighted row OOF"),
        ("group_oof", "Group OOF"),
        ("mahal_group_oof", "Mahalanobis group OOF"),
    ]
    datasets = [
        ("Belgian Beer LOGO (22 unseen styles)", "Beer LOGO", "o", BLUE, -0.15),
        ("DREAM Olfaction LOCO (6 unseen classes)", "DREAM LOCO", "s", GOLD, 0.15),
    ]
    y = np.arange(len(methods))
    values = results.loc[results["nominal"] == "90%"].set_index(["dataset", "scheme_id"])
    ax.axvline(90, color=GRAY, linestyle="--", lw=0.85, zorder=2)
    weighted = []
    for dataset, label, marker, color, offset in datasets:
        rates = [100 * values.loc[(dataset, key), "joint_cov"] for key, _ in methods]
        ax.scatter(rates, y + offset, marker=marker, color=color, label=label, s=21, zorder=3)
        weighted.append(100 * values.loc[(dataset, "weighted_row_oof"), "joint_unbounded_frac"])
    ax.set_yticks(y, [label for _, label in methods])
    ax.set(xlim=(77.5, 100), xticks=[80, 85, 90, 95, 100], ylim=(4.5, -0.6),
           xlabel="Empirical joint coverage (%)")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.55)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2,
              frameon=False, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.0)
    return weighted


def main():
    df8 = pd.read_csv(RES_DIR / "exp8_nonlinear_oracle.csv")
    with (RES_DIR / "exp9_nested_stacking.json").open(encoding="utf-8") as stream:
        weights = json.load(stream)["weights"]
    df10 = pd.read_csv(RES_DIR / "exp10_logo_weighted_conformal.csv")

    fig = plt.figure(figsize=(119 / 25.4, 155 / 25.4), facecolor="white")
    ax_a = fig.add_axes([0.145, 0.728, 0.815, 0.213])
    ax_b = fig.add_axes([0.155, 0.450, 0.790, 0.161])
    ax_c = fig.add_axes([0.390, 0.146, 0.555, 0.163])
    plot_oracle(ax_a, df8)
    plot_weights(ax_b, weights)
    beer_unbounded, dream_unbounded = plot_joint_coverage(ax_c, df10)

    fig.text(0.035, 0.964, "(a) Nonlinear attribution oracle", fontsize=10.0, weight="bold")
    fig.text(0.035, 0.663, "(b) Nested stacking weights", fontsize=10.0, weight="bold")
    fig.text(0.035, 0.362, "(c) Held-out-group coverage at nominal 90%", fontsize=10.0, weight="bold")
    fig.text(0.035, 0.024, f"Weighted joint intervals were unbounded for {beer_unbounded:.1f}% of Beer\n"
                         f"and {dream_unbounded:.1f}% of DREAM test rows.", fontsize=8.2,
             color=GRAY, linespacing=1.25)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MAN_FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure_name = "figS1_robustness_diagnostics"
    pdf = FIG_DIR / f"{figure_name}.pdf"
    fig.savefig(pdf, metadata={"Title": "Supplementary diagnostics"})
    fig.savefig(FIG_DIR / f"{figure_name}.png", dpi=300)
    plt.close(fig)
    shutil.copy2(pdf, MAN_FIG_DIR / pdf.name)
    if ESM_DIR.is_dir():
        shutil.copy2(pdf, ESM_DIR / "FigS1.pdf")
    print(f"Generated Fig. S1 at {pdf}")


if __name__ == "__main__":
    main()
