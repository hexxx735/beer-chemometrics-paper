# Structure-Constrained Multi-Output Learning, Conformal Uncertainty Quantification, and Defect-Constrained Sparse Counterfactual Editing for Chemical–Sensory Profiles

**Author:** Xuewei He (Zhejiang A&F University, Hangzhou 311300, China)  
**ORCID:** [0009-0001-8908-2246](https://orcid.org/0009-0001-8908-2246)  
**Contact:** `3441472104@qq.com`

Reproducible code, strictly leak-free experimental benchmarks, semi-synthetic oracles, and LaTeX manuscript sources accompanying the research manuscript.

## Benchmarks Covered

1. **Belgian Commercial Beer** ($n=250, p=225, q=50$, 22 fine styles) — Schreurs et al. (*Nature Communications*, 2024)
2. **DREAM Olfaction** ($n=338$, fold-local $p \approx 202$, $q=21$, 6 chemical classes) — Keller et al. (*Science*, 2017) / Pyrfume
3. **UCI Wine Quality** ($n=6{,}497, p=11, q=1$, Red & White, 7 ordinal grades) — Cortez et al. (*Decision Support Systems*, 2009)

## Zero-Leakage Validation Highlights

- **Fold-local aligned graphs:** Feature and target Laplacians $(L_X, L_Y)$ are rebuilt strictly inside each outer and inner training fold directly from aligned predictor and response columns (`src/leakfree_protocol.py`); pre-computed dataset-wide correlation tables are never used in supervised cross-validation.
- **Exact split-conformal marginal & simultaneous joint UQ:** Disjoint 20% calibration splits inside every outer training fold deliver exact finite-sample per-target marginal and simultaneous $q$-target joint intervals, while stacking weights and ordinal cutpoints are learned exclusively from inner-CV out-of-fold predictions on the remaining 80% proper-training subset.
- **Held-out-source independent counterfactual evaluation:** Leave-One-Source-Out (LOSO, Beer) and 5-fold source holdouts (Wine, DREAM) evaluate Sparse Manifold-Constrained Editing (SMCE, Algorithm 1) with decoupled independent frozen tree-ensemble evaluators and matched-budget guard ablations.

## Project Structure

```text
beer-chemometrics-paper/
├── data/
│   ├── raw/                                    # Primary Benchmark: Belgian Beer
│   └── external/
│       ├── wine_quality/                       # External Benchmark 1: UCI Wine Quality
│       └── dream_olfaction/                    # External Benchmark 2: DREAM Olfaction
├── src/
│   ├── leakfree_protocol.py                    # Shared fold-local graphs, exact split-conformal & inner-OOF helper module
│   ├── exp1_stale_hops_proxy.py                # Exp 1: Domain-filtered L1 defect proxy + exact one-sided split-conformal UQ
│   ├── exp2_style_gate.py                      # Exp 2: Fold-local 22-style calibrated gate + exact split-conformal LAC sets
│   ├── exp3_dual_graph_ordinal_conformal.py    # Exp 3: Fold-local Dual-Graph Sylvester + nested stacking + LOGO + inner-OOF ordinal
│   ├── exp4_deconfounded_graph_attribution.py  # Exp 4: Semi-synthetic linear oracle + penalty-matched group-adjusted stability
│   ├── exp5_sparse_conformal_counterfactual.py # Exp 5: Beer LOSO SMCE + matched-budget guard ablations + independent evaluator
│   ├── exp6_ext_wine_quality.py                # Exp 6: UCI Wine Quality unified 3-module benchmark + held-out recourse
│   ├── exp7_ext_dream_olfaction.py             # Exp 7: DREAM Olfaction unified 4-part benchmark + held-out recourse
│   ├── exp8_nonlinear_oracle.py                # Exp 8: Nonlinear + pairwise-synergy oracle across all 3 benchmarks (90 trials)
│   ├── exp9_nested_cv_stacking.py              # Exp 9: Single-source-of-truth nested inner-CV stacking summary
│   ├── exp10_logo_weighted_conformal.py        # Exp 10: LOGO / LOCO marginal & simultaneous joint shift-aware conformal UQ
│   ├── run_timed_reproduction.py               # Timed end-to-end reproduction harness (15/15 scripts, 11.3 min on CPU)
│   └── generate_*.py                           # Minimalist publication-ready vector PDF & 300-DPI PNG figure scripts
├── results/                                    # Reproducible CSV & JSON experimental logs
├── figures/                                    # Generated vector PDF & PNG figures
├── manuscript/
│   ├── main.tex / main.pdf                     # Springer Nature sn-jnl manuscript (32 pp., 3 Propositions, 11 Tables, 6 Figures)
│   ├── supplementary.tex / supplementary.pdf   # Online Resource 1 / Supplementary Information (6 pp., Tables S1–S4, Fig. S1)
│   ├── references.bib                          # 40 verified pure-ASCII BibTeX references
│   ├── sn-jnl.cls / sn-mathphys-num.bst        # Springer Nature LaTeX document class and bibliography style
│   └── graphical_abstract.png                  # Standalone 300-DPI Graphical Abstract
├── run_all.sh                                  # One-command full reproduction script
├── requirements.txt                            # Python dependency specification
└── LICENSE                                     # MIT License
```

## One-Command Reproduction

Install dependencies from `requirements.txt` (Python 3.10+), then run:

```bash
bash run_all.sh
```

End-to-end runtime across all 10 zero-leakage experiments and 5 figure scripts is approximately **11.3 minutes** (`675.4 s`) on a standard 10-core Apple Silicon CPU (no GPU required).
