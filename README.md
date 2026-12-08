# Structure-Constrained Multi-Output Learning and Conformal-Safe Counterfactual Recourse for High-Dimensional Small-Sample Chemical–Sensory Profiles

**Author:** Xuewei He (Zhejiang A&F University, Hangzhou 311300, China)  
**ORCID:** [0009-0001-8908-2246](https://orcid.org/0009-0001-8908-2246)  
**Contact:** `3441472104@qq.com`

Reproducible code, experimental benchmarks, and LaTeX manuscript sources accompanying the research manuscript.

## Benchmarks Covered

1. **Belgian Commercial Beer** ($n=250, p=225, q=50$, 22 fine styles) — Schreurs et al. (*Nature Communications*, 2024)
2. **DREAM Olfaction** ($n=338, p=206, q=21$, 6 chemical classes) — Keller et al. (*Science*, 2017) / Pyrfume
3. **UCI Wine Quality** ($n=6{,}497, p=11, q=1$, Red & White, 7 ordinal grades) — Cortez et al. (*Decision Support Systems*, 2009)

## Project Structure

```text
beer-chemometrics-paper/
├── data/
│   ├── raw/                                    # Primary Benchmark: Belgian Beer
│   └── external/
│       ├── wine_quality/                       # External Benchmark 1: UCI Wine Quality
│       └── dream_olfaction/                    # External Benchmark 2: DREAM Olfaction
├── src/
│   ├── exp1_stale_hops_proxy.py                # Exp 1: Domain-guided L1 aging proxy + Cross-Conformal upper bound
│   ├── exp2_style_gate.py                      # Exp 2: Shrinkage-LDA / Hierarchical / Calibrated ensemble style gate + Conformal sets
│   ├── exp3_dual_graph_ordinal_conformal.py    # Exp 3: Dual-Graph Sylvester multi-output regression + LOGO + Ordinal calibration + Conformal UQ
│   ├── exp4_deconfounded_graph_attribution.py  # Exp 4: Semi-synthetic oracle + Style-deconfounded size-normalized module attribution
│   ├── exp5_sparse_conformal_counterfactual.py # Exp 5: SM-CSCE Pareto sweep & chemical feasibility audit
│   ├── exp6_ext_wine_quality.py                # Exp 6: Cross-dataset validation on UCI Wine Quality
│   ├── exp7_ext_dream_olfaction.py             # Exp 7: Cross-dataset validation on DREAM Olfaction
│   ├── exp8_nonlinear_oracle.py                # Exp 8: Nonlinear + pairwise-synergy oracle across all 3 benchmarks
│   ├── exp9_nested_cv_stacking.py              # Exp 9: Leak-free nested inner-CV automatic simplex stacking
│   ├── exp10_logo_weighted_conformal.py        # Exp 10: Covariate-shift & group-exchangeable conformal UQ under LOGO / LOCO
│   ├── run_timed_reproduction.py               # Timed end-to-end reproduction harness (15/15 scripts, ~8.3 min on CPU)
│   └── generate_*.py                           # Publication-ready vector PDF & 300-DPI PNG figure scripts
├── results/                                    # Reproducible CSV & JSON experimental logs
├── figures/                                    # Generated vector PDF & PNG figures
├── manuscript/
│   ├── main.tex / main.pdf                     # Springer Nature sn-jnl manuscript (33 pp., 3 Propositions, 10 Tables, 6 Figures)
│   ├── supplementary.tex / supplementary.pdf   # Online Resource 1 / Supplementary Information (8 pp., Tables S1–S4, Fig. S1)
│   ├── references.bib                          # 39 verified BibTeX references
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

End-to-end runtime across all 10 experiments and 5 figure scripts is approximately **8.3 minutes** on a standard 10-core Apple Silicon CPU (no GPU required).
