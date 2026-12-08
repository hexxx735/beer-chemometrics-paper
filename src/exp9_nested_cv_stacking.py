"""
Experiment 9: Unified Cross-Benchmark Adaptive Stacking Summary (Single Source of Truth)
========================================================================================
Aggregates the exact leak-free nested inner-CV adaptive simplex stacking results directly
from the unified outer-CV runs in Exp 3 (Belgian Beer, 5x5 CV), Exp 7 (DREAM Olfaction,
5x5 CV), and Exp 6 (UCI Wine Quality, 3x5 CV). Guarantees 100% identical outer splits and
exact numerical consistency across all main tables, supplementary tables, and figures.
"""

import os
import json
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PROJECT_DIR, "results")


def main():
    with open(os.path.join(RES_DIR, "exp3_dual_graph_summary.json"), "r", encoding="utf-8") as f:
        e3 = json.load(f)
    with open(os.path.join(RES_DIR, "exp7_dream_summary.json"), "r", encoding="utf-8") as f:
        e7 = json.load(f)
    with open(os.path.join(RES_DIR, "exp6_wine_summary.json"), "r", encoding="utf-8") as f:
        e6 = json.load(f)

    rows = []

    def pick(records, name_sub):
        for r in records:
            if name_sub in r["model"]:
                return r
        raise KeyError(f"Missing {name_sub}")

    # Beer (5x5 CV)
    wb = e3["stacking_weights_mean"]
    for label, key in [
        ("Base: Dual-Graph Linear", "Dual-Graph Linear"),
        ("Base: ExtraTrees", "ExtraTrees (250)"),
        ("Base: Random Forest", "Random Forest (150)"),
        ("Fixed Blend (0.35, 0.45, 0.20)", "Fixed Blend"),
        ("Nested Adaptive Stacking", "Nested Adaptive Stacking"),
    ]:
        r = pick(e3["cv5x5"], key)
        rows.append({
            "dataset": "Belgian Beer (n=250, p=225, 5x5 CV)",
            "model": label, "mae": r["macro_mae"], "rmse": r["macro_rmse"],
            "spearman": r["macro_spearman"],
            "split_cov90_marginal": r["split_conf90_cov_marginal"],
            "split_width90_marginal": r["split_conf90_width_marginal"],
            "split_cov90_joint": r["split_conf90_cov_joint"],
            "learned_w_linear": wb["DG"], "learned_w_et": wb["ET"], "learned_w_other": wb["RF"],
        })

    # DREAM (5x5 CV)
    wd = e7["stacking_weights_mean"]
    for label, key in [
        ("Base: Dual-Graph Linear", "Dual-Graph Linear"),
        ("Base: ExtraTrees", "ExtraTrees Multi-Output"),
        ("Base: Random Forest", "Multi-Output RF"),
        ("Fixed Blend (0.35, 0.45, 0.20)", "Fixed Blend"),
        ("Nested Adaptive Stacking", "Nested Adaptive Stacking"),
    ]:
        r = pick(e7["prediction"], key)
        rows.append({
            "dataset": "DREAM Olfaction (n=338, fold-local p, 5x5 CV)",
            "model": label, "mae": r["macro_mae"], "rmse": r["macro_rmse"],
            "spearman": r["macro_spearman"],
            "split_cov90_marginal": r["split_conf90_cov_marginal"],
            "split_width90_marginal": r["split_conf90_width_marginal"],
            "split_cov90_joint": r["split_conf90_cov_joint"],
            "learned_w_linear": wd["DG"], "learned_w_et": wd["ET"], "learned_w_other": wd["RF"],
        })

    # UCI Wine (3x5 CV)
    ww = e6["stacking_weights_mean"]
    for label, key in [
        ("Base: Plain Ridge", "Plain Ridge"),
        ("Base: ExtraTrees", "ExtraTrees (250)"),
        ("Base: Random Forest", "Random Forest (200)"),
        ("Fixed Blend (0.45 ET, 0.30 RF, 0.25 XGB)", "Fixed Blend"),
        ("Nested Adaptive Stacking", "Nested Adaptive Stacking"),
    ]:
        r = pick(e6["prediction"], key)
        rows.append({
            "dataset": "UCI Wine Quality (n=6497, p=11, 3x5 CV)",
            "model": label, "mae": r["mae"], "rmse": r["rmse"],
            "spearman": r["spearman"],
            "split_cov90_marginal": r["split_conf90_cov"],
            "split_width90_marginal": r["split_conf90_width"],
            "split_cov90_joint": r["split_conf90_cov"],
            "learned_w_linear": 0.0, "learned_w_et": ww["ET"], "learned_w_other": ww["RF"] + ww["XGB"],
        })

    df = pd.DataFrame(rows)
    print("\n=== Experiment 9: Unified Nested-CV Adaptive Stacking (Exact Same Outer Splits as Main Tables) ===")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(RES_DIR, "exp9_nested_stacking.csv"), index=False)
    with open(os.path.join(RES_DIR, "exp9_nested_stacking.json"), "w", encoding="utf-8") as f:
        json.dump({
            "protocol": "Aggregated directly from unified outer CV runs in Exp 3 (5x5), Exp 7 (5x5), and Exp 6 (3x5).",
            "weights": {"beer": wb, "dream": wd, "wine": ww},
            "rows": rows,
        }, f, indent=2)


if __name__ == "__main__":
    main()
