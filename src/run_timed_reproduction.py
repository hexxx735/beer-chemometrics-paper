"""
End-to-End Clean Reproduction & Wall-Clock Runtime Benchmark
============================================================
Runs all 10 experiments (Exp 1 - Exp 10) and all 5 figure-generation scripts sequentially
using the active Python interpreter, recording wall-clock execution time, exit status,
and platform specs for Supplementary Table S4 (Computational Efficiency & Reproducibility).
"""

import os
import sys
import json
import time
import platform
import subprocess
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get("PYTHON_BIN", sys.executable)
RES_DIR = os.path.join(PROJECT_DIR, "results")

SCRIPTS = [
    ("Exp 1", "src/exp1_stale_hops_proxy.py", "Beer stale_hops L1 proxy & exact split-conformal UQ (5x5 CV)"),
    ("Exp 2", "src/exp2_style_gate.py", "Beer 22-style fold-local gate & split-conformal LAC (5x3 CV)"),
    ("Exp 3", "src/exp3_dual_graph_ordinal_conformal.py", "Beer 50-target fold-local Dual-Graph, stacking, LOGO & ordinal"),
    ("Exp 4", "src/exp4_deconfounded_graph_attribution.py", "Beer linear oracle (30x) & penalty-matched stability attribution"),
    ("Exp 5", "src/exp5_sparse_conformal_counterfactual.py", "Beer LOSO SMCE ablations & independent evaluator (44 requests)"),
    ("Exp 6", "src/exp6_ext_wine_quality.py", "UCI Wine Quality unified 3-module benchmark (n=6,497)"),
    ("Exp 7", "src/exp7_ext_dream_olfaction.py", "DREAM Olfaction fold-local 4-part benchmark (n=338, p_tr~202)"),
    ("Exp 8", "src/exp8_nonlinear_oracle.py", "Nonlinear + synergy oracle across 3 benchmarks (90 trials)"),
    ("Exp 9", "src/exp9_nested_cv_stacking.py", "Unified nested inner-CV stacking summary across 3 benchmarks"),
    ("Exp 10", "src/exp10_logo_weighted_conformal.py", "LOGO / LOCO marginal & joint conformal UQ (5 schemes)"),
    ("Figs", "src/generate_graphical_abstract.py", "Fig. 1 framework workflow diagram (PDF + PNG)"),
    ("Figs", "src/generate_standalone_graphical_abstract.py", "Standalone Graphical Abstract (PNG + PDF)"),
    ("Figs", "src/generate_paper_figures.py", "Figs. 3-6 Beer minimalist multi-panel plots"),
    ("Figs", "src/generate_cross_dataset_figure.py", "Fig. 2 cross-dataset master figure + summary CSV"),
    ("Figs", "src/generate_supp_figure.py", "Fig. S1 3-panel robustness diagnostics"),
]


def main():
    env = os.environ.copy()
    env["MPLCONFIGDIR"] = "/tmp/mpl_cache"

    rows = []
    t_total_start = time.perf_counter()
    print(f"Host: {platform.system()} {platform.machine()} | CPUs: {os.cpu_count()} | Python: {PY}")
    print("=" * 88)

    for tag, rel_path, desc in SCRIPTS:
        full_path = os.path.join(PROJECT_DIR, rel_path)
        t0 = time.perf_counter()
        proc = subprocess.run([PY, full_path], cwd=PROJECT_DIR, env=env, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        status = "PASS" if proc.returncode == 0 else f"FAIL({proc.returncode})"
        print(f"[{tag:6s}] {status:6s} | {dt:6.2f}s | {rel_path}")
        if proc.returncode != 0:
            print("  STDERR:", proc.stderr[-500:])
            sys.exit(1)
        rows.append({
            "stage": tag,
            "script": rel_path,
            "description": desc,
            "runtime_sec": round(dt, 2),
            "status": status,
        })

    tot_sec = time.perf_counter() - t_total_start
    print("=" * 88)
    print(f"ALL {len(SCRIPTS)} SCRIPTS PASSED END-TO-END IN {tot_sec:.2f}s ({tot_sec/60:.2f} min)!")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "runtime_benchmark.csv"), index=False)
    with open(os.path.join(RES_DIR, "runtime_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump({
            "platform": f"{platform.system()} {platform.machine()}",
            "cpu_count": os.cpu_count(),
            "total_runtime_sec": round(tot_sec, 2),
            "stages": rows,
        }, f, indent=2)


if __name__ == "__main__":
    main()
