# Structure-Constrained Multi-Output Learning, Conformal Uncertainty Quantification, and Defect-Constrained Sparse Counterfactual Editing for Chemical–Sensory Profiles

**Author (First & Corresponding Author):** Xuewei He (School of Artificial Intelligence, Zhejiang A&F University, 666 Wusu Street, Lin'an District, Hangzhou 311300, Zhejiang, China)  
**ORCID:** [0009-0001-8908-2246](https://orcid.org/0009-0001-8908-2246)  
**Contact:** `3441472104@qq.com`

Reproducible code, strictly leak-free experimental benchmarks, profile-grouped split audits, semi-synthetic oracles, and Springer Nature (`sn-jnl`) LaTeX manuscript sources accompanying the research manuscript submitted to *Applied Intelligence*.

## Benchmarks Covered

1. **Belgian Commercial Beer** ($n=250, p=225, q=50$, 22 fine styles) — Schreurs et al. (*Nature Communications*, 2024)
2. **DREAM Olfaction** ($n=338$, fold-local $p \approx 202$, $q=21$, 6 chemical classes) — Keller et al. (*Science*, 2017) / Pyrfume (*Scientific Data*, 2024)
3. **UCI Wine Quality** ($n=6{,}497$, 5,318 distinct 11-feature chemical profiles, $p=11, q=1$, Red & White, 7 ordinal grades) — Cortez et al. (*Decision Support Systems*, 2009)

## Key Validation & Revision Safeguards

- **Profile-grouped Wine holdouts (`exp6_wine_split_audit.json`):** Identical 11-variable physicochemical profiles across UCI Wine Quality's 6,497 rows are grouped together across outer `StratifiedGroupKFold`, proper-training/calibration, inner-OOF, and 5-fold counterfactual source holdouts (zero identical-profile overlap between training and evaluation).
- **Penalty-matched Beer controls & tree-only stacking:** In addition to fold-local dual-graph Sylvester regression and nested inner-CV stacking, Exp 3 evaluates matched-ridge ($\lambda_0=250$) graph ablations and tree-only stacking (`ET + RF`) on identical outer folds (`Table S4`).
- **Unseen-group shift conformal diagnostics (`exp10`):** Weighted row-OOF conformal quantiles explicitly place test-point mass at $+\infty$, reporting both empirical coverage, finite-only mean interval widths, and the exact fraction of unbounded rows (`26.8%` Beer / `28.4%` DREAM at nominal 90%), with fold-local DREAM preprocessing inside every inner and outer fold.
- **Held-out-source independent counterfactual evaluation:** Leave-One-Source-Out (LOSO, Beer) and 5-fold source holdouts (Wine, DREAM) evaluate Sparse Manifold-Constrained Editing (SMCE, Algorithm 1) with decoupled independent frozen tree-ensemble evaluators, matched-budget guard ablations, and explicit abstention accounting.

## Project Structure

```text
beer-chemometrics-paper/
├── data/
│   ├── raw/                                    # Primary Benchmark: Belgian Beer
│   └── external/
│       ├── wine_quality/                       # External Benchmark 1: UCI Wine Quality
│       └── dream_olfaction/                    # External Benchmark 2: DREAM Olfaction
├── src/
│   ├── leakfree_protocol.py                    # Shared fold-local graphs, split-conformal & inner-OOF helper module
│   ├── exp1_stale_hops_proxy.py                # Exp 1: Domain-filtered L1 defect proxy + one-sided split-conformal UQ
│   ├── exp2_style_gate.py                      # Exp 2: Fold-local 22-style calibrated gate + split-conformal LAC sets
│   ├── exp3_dual_graph_ordinal_conformal.py    # Exp 3: Fold-local Dual-Graph, matched controls, tree-only stack & ordinal
│   ├── exp4_deconfounded_graph_attribution.py  # Exp 4: Semi-synthetic linear oracle + penalty-matched stability
│   ├── exp5_sparse_conformal_counterfactual.py # Exp 5: Beer LOSO SMCE + matched-budget guard ablations + independent eval
│   ├── exp6_ext_wine_quality.py                # Exp 6: UCI Wine Quality profile-grouped 3-module benchmark + recourse
│   ├── exp7_ext_dream_olfaction.py             # Exp 7: DREAM Olfaction fold-local 4-part benchmark + recourse
│   ├── exp8_nonlinear_oracle.py                # Exp 8: Nonlinear + pairwise-synergy oracle across 3 benchmarks (90 trials)
│   ├── exp9_nested_cv_stacking.py              # Exp 9: Unified nested inner-CV stacking summary
│   ├── exp10_logo_weighted_conformal.py        # Exp 10: LOGO / LOCO conformal diagnostics with unbounded-interval tracking
│   ├── run_timed_reproduction.py               # Sequential reproduction script
│   └── generate_*.py                           # Minimalist publication-ready vector PDF & 300-DPI PNG figure scripts
├── results/                                    # Reproducible CSV, JSON, split-audit & revision run logs
├── figures/                                    # Generated vector PDF & PNG figures
├── manuscript/
│   ├── main.tex / main.pdf                     # Springer Nature sn-jnl manuscript (31 pp., 3 Propositions, 11 Tables, 6 Figures)
│   ├── supplementary.tex / supplementary.pdf   # Online Resource 1 / Supplementary Information (6 pp., Tables S1–S4, Fig. S1)
│   ├── references.bib                          # 40 verified pure-ASCII BibTeX references
│   ├── sn-jnl.cls / sn-mathphys-num.bst        # Springer Nature official LaTeX document class and bibliography style
│   └── graphical_abstract.png                  # Standalone 300-DPI Graphical Abstract
├── DATA_SHA256.txt / restore_data.py           # SHA-256 input verification & snapshot data restoration helper
├── run_all.sh                                  # One-command full reproduction script
├── requirements.txt / requirements-tested.txt  # Python dependency specifications
└── LICENSE                                     # MIT License
```

## Reproduction

Install dependencies from `requirements.txt` (or `requirements-tested.txt`, Python 3.10+), verify or restore input checksums via `python restore_data.py` if starting from Online Resource 2 (`ESM_2.zip`), then run:

```bash
bash run_all.sh
```
