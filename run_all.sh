#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# One-command full reproduction script for all 10 experiments and 7 publication figures
PY="${PYTHON_BIN:-python3}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl-cache}"

echo "=== Running Primary Belgian Beer Experiments (Exp 1 - Exp 5) ==="
"$PY" src/exp1_stale_hops_proxy.py
"$PY" src/exp2_style_gate.py
"$PY" src/exp3_dual_graph_ordinal_conformal.py
"$PY" src/exp4_deconfounded_graph_attribution.py
"$PY" src/exp5_sparse_conformal_counterfactual.py

echo "=== Running External Benchmark Validation (Exp 6 Wine & Exp 7 DREAM) ==="
"$PY" src/exp6_ext_wine_quality.py
"$PY" src/exp7_ext_dream_olfaction.py

echo "=== Running Supplementary Robustness Stress-Tests (Exp 8 - Exp 10) ==="
"$PY" src/exp8_nonlinear_oracle.py
"$PY" src/exp9_nested_cv_stacking.py
"$PY" src/exp10_logo_weighted_conformal.py

echo "=== Generating All Publication Figures & Graphical Abstract ==="
"$PY" src/generate_graphical_abstract.py
"$PY" src/generate_standalone_graphical_abstract.py
"$PY" src/generate_paper_figures.py
"$PY" src/generate_cross_dataset_figure.py
"$PY" src/generate_supp_figure.py

echo "All 10 experiments and figures reproduced successfully!"
