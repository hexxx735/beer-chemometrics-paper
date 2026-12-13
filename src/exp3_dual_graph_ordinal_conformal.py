"""
Experiment 3: Dual-Graph Multi-Output Prediction, Ordinal Calibration and Split-Conformal UQ
==========================================================================================
Belgian Beer (n=250, p=225 chemical features, q=50 sensory targets), 5x5 repeated K-fold.

Leak-free protocol (see leakfree_protocol.py):
- Feature graph L_X and target graph L_Y are rebuilt INSIDE every training set from Spearman
  correlations of X[train] and Y[train]; targets are aligned by column name (4.csv order).
  (The pre-computed 5.csv correlation matrix is NOT used: its rows follow a different target
   order and it is computed on all 250 beers.)
- Split-conformal intervals: calibration set = 20% of the outer training fold, disjoint from every
  fitted object (models, stacking weights). Reported: per-target marginal coverage and joint
  (simultaneous all-50-target) coverage.
- Ordinal cut-points and adaptive stacking weights are learned on inner OOF predictions computed
  inside the outer training fold only.
- All models (single, ablations, fixed blends, nested adaptive stacking) share the SAME outer splits.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import spearmanr
from sklearn.model_selection import RepeatedKFold, LeaveOneGroupOut
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import recall_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakfree_protocol import (infold_laplacians, outer_fold_bank, combine_banks, conformal_metrics,
                               simplex_weights, nadeau_bengio_t)

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "raw")
RES_DIR = os.path.join(PROJECT_DIR, "results")

DROP_COLS = ["kcalperc", "esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum", "X3.methyl.2.butenal"]
CUM_PROBS = [0.3977, 0.6602, 0.8338, 0.9484, 0.9912, 0.9992]   # fixed 7-grade scorecard rarity
ALPHA = 0.10


def load_data():
    df1 = pd.read_csv(os.path.join(DATA_DIR, "1.csv"))
    df4 = pd.read_csv(os.path.join(DATA_DIR, "4.csv"))
    meta = {"beer", "beer_id", "tasting_category_fine"}
    feat_225 = [c for c in df1.columns if c not in meta and c not in DROP_COLS]
    sens_50 = [c for c in df4.columns if c not in meta]
    assert (df1["beer"].values == df4["beer"].values).all() if "beer" in df4.columns else True
    X = df1[feat_225].values.astype(float)
    Y = df4[sens_50].values.astype(float)
    return X, Y, df1["tasting_category_fine"].values, feat_225, sens_50


class DualGraphMultiTaskRegressor:
    """
    min_W 0.5||Y - XW||_F^2 + 0.5 lam0||W||_F^2 + 0.5 lamX tr(W^T L_X W) + 0.5 lamY tr(W L_Y W^T)
    Stationarity: (X^T X + lam0 I + lamX L_X) W + W (lamY L_Y) = X^T Y  (Sylvester), solved exactly
    by eigendecomposition in O(p^3 + q^3).
    """
    def __init__(self, lam0=500.0, lamX=0.0, lamY=0.0, L_x=None, L_y=None):
        self.lam0, self.lamX, self.lamY, self.L_x, self.L_y = lam0, lamX, lamY, L_x, L_y

    def fit(self, X, Y):
        self.y_mean_ = Y.mean(axis=0, keepdims=True)
        Yc = Y - self.y_mean_
        A = X.T @ X + self.lam0 * np.eye(X.shape[1])
        if self.lamX > 0:
            A = A + self.lamX * self.L_x
        if self.lamY > 0:
            ea, Ua = eigh(A)
            eb, Ub = eigh(self.lamY * self.L_y)
            Wt = (Ua.T @ (X.T @ Yc) @ Ub) / np.maximum(ea[:, None] + eb[None, :], 1e-12)
            self.W_ = Ua @ Wt @ Ub.T
        else:
            self.W_ = np.linalg.solve(A, X.T @ Yc)
        return self

    def predict(self, X):
        return X @ self.W_ + self.y_mean_


def make_prep():
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("asinh", FunctionTransformer(np.arcsinh, validate=False)),
                     ("sc", StandardScaler())])


def main():
    X, Y, styles, feat_225, sens_50 = load_data()
    n, q = Y.shape
    splits = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(X))
    n_rep = 5

    lap_cache = {}

    def laps(idx):
        key = hash(np.asarray(idx).tobytes())
        if key not in lap_cache:
            Xi = SimpleImputer(strategy="median").fit_transform(X[idx])
            lap_cache[key] = infold_laplacians(np.arcsinh(Xi), Y[idx], thr_x=0.5, thr_y=0.35)
        return lap_cache[key]

    def dg_fn(lam0, lamX, lamY):
        def f(tr, ev):
            prep = make_prep()
            Xtr, Xev = prep.fit_transform(X[tr]), prep.transform(X[ev])
            Lx, Ly = laps(tr) if (lamX > 0 or lamY > 0) else (None, None)
            return DualGraphMultiTaskRegressor(lam0, lamX, lamY, Lx, Ly).fit(Xtr, Y[tr]).predict(Xev)
        return f

    def median_fn(tr, ev):
        return np.tile(np.median(Y[tr], axis=0), (len(ev), 1))

    def pls_fn(tr, ev):
        prep = make_prep()
        return PLSRegression(n_components=12).fit(prep.fit_transform(X[tr]), Y[tr]).predict(prep.transform(X[ev]))

    def rf_fn(tr, ev):
        imp = SimpleImputer(strategy="median")
        rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=2, max_features=1.0, random_state=42, n_jobs=-1)
        return rf.fit(imp.fit_transform(X[tr]), Y[tr]).predict(imp.transform(X[ev]))

    def et_fn(tr, ev):
        imp = SimpleImputer(strategy="median")
        et = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1)
        return et.fit(imp.fit_transform(X[tr]), Y[tr]).predict(imp.transform(X[ev]))

    base_models = [
        ("Training Median", median_fn, False),
        ("Plain Ridge (lam0=1000)", dg_fn(1000.0, 0.0, 0.0), False),
        ("Ridge Tuned (lam0=500)", dg_fn(500.0, 0.0, 0.0), False),
        ("Matched Ridge (lam0=250)", dg_fn(250.0, 0.0, 0.0), False),
        ("Matched Feature Graph (lam0=250)", dg_fn(250.0, 500.0, 0.0), False),
        ("Matched Target Graph (lam0=250)", dg_fn(250.0, 0.0, 80.0), False),
        ("Ablation: Feature Graph G_X only", dg_fn(300.0, 500.0, 0.0), False),
        ("Ablation: Target Graph G_Y only", dg_fn(500.0, 0.0, 80.0), False),
        ("Dual-Graph Linear (G_X + G_Y)", dg_fn(250.0, 500.0, 80.0), True),
        ("PLS-R (12 comps)", pls_fn, False),
        ("Random Forest (150)", rf_fn, True),
        ("ExtraTrees (250)", et_fn, True),
    ]
    DG, RF, ET = "Dual-Graph Linear (G_X + G_Y)", "Random Forest (150)", "ExtraTrees (250)"

    # banks[model][fold_idx]
    banks = {name: [] for name, _, _ in base_models}
    for fi, (tr, te) in enumerate(splits):
        for name, fn, need_inner in base_models:
            banks[name].append(outer_fold_bank(fn, tr, te, seed=fi, need_inner=need_inner))
        print(f"  outer fold {fi + 1}/25 done", flush=True)

    # Composite predictors on the same outer folds
    banks["Fixed Hybrid: 0.4 DG + 0.6 ET"] = [combine_banks([banks[DG][i], banks[ET][i]], [0.4, 0.6]) for i in range(25)]
    banks["Fixed Blend: 0.35 DG + 0.45 ET + 0.20 RF"] = [
        combine_banks([banks[DG][i], banks[ET][i], banks[RF][i]], [0.35, 0.45, 0.20]) for i in range(25)]
    stack_w = []
    stack_banks = []
    tree_stack_banks = []
    tree_stack_weights = []
    for i, (tr, te) in enumerate(splits):
        bd, be, br = banks[DG][i], banks[ET][i], banks[RF][i]
        w = simplex_weights([bd["P_in"], be["P_in"], br["P_in"]], Y[bd["prop"]])
        stack_w.append(w)
        stack_banks.append(combine_banks([bd, be, br], list(w)))
        tree_weights = simplex_weights([be["P_in"], br["P_in"]], Y[be["prop"]])
        tree_stack_weights.append(tree_weights)
        tree_stack_banks.append(combine_banks([be, br], list(tree_weights)))
    banks["Nested Adaptive Stacking (DG, ET, RF)"] = stack_banks
    banks["Nested Tree-Only Stacking (ET, RF)"] = tree_stack_banks

    # ---------------- metrics
    rows, fold_maes = [], {}
    for name, blist in banks.items():
        rep_mae, rep_sp, rep_rmse = [], [], []
        P_full = np.zeros((n_rep, n, q))
        fm, cm, wm, cj, wj = [], [], [], [], []
        for i, (tr, te) in enumerate(splits):
            b = blist[i]
            P_full[i // 5, te] = b["P_te"]
            fm.append(float(np.mean(np.abs(Y[te] - b["P_te"]))))
            c = conformal_metrics(Y, te, b, ALPHA)
            cm.append(c["cov_marginal"]); wm.append(c["width_marginal"])
            cj.append(c["cov_joint"]); wj.append(c["width_joint"])
        for r in range(n_rep):
            P = P_full[r]
            rep_mae.append(np.mean(np.abs(Y - P)))
            rep_rmse.append(np.mean(np.sqrt(np.mean((Y - P) ** 2, axis=0))))
            sps = [spearmanr(Y[:, j], P[:, j])[0] for j in range(q)]
            rep_sp.append(np.mean([0.0 if np.isnan(s) else s for s in sps]))
        fold_maes[name] = fm
        rows.append({
            "model": name,
            "macro_mae": float(np.mean(rep_mae)), "macro_mae_std": float(np.std(rep_mae)),
            "macro_rmse": float(np.mean(rep_rmse)), "macro_spearman": float(np.mean(rep_sp)),
            "split_conf90_cov_marginal": float(np.mean(cm)), "split_conf90_width_marginal": float(np.mean(wm)),
            "split_conf90_cov_joint": float(np.mean(cj)), "split_conf90_width_joint": float(np.mean(wj)),
        })
    df_res = pd.DataFrame(rows).sort_values("macro_mae").reset_index(drop=True)
    print("\n=== Exp 3A: 50-target prediction + split-conformal UQ (5x5 CV, identical outer splits) ===")
    print(df_res.to_string(index=False))
    W = np.array(stack_w)
    print(f"Nested stacking weights (mean over 25 folds): DG={W[:,0].mean():.3f} ET={W[:,1].mean():.3f} RF={W[:,2].mean():.3f}")

    ntr, nte = len(splits[0][0]), len(splits[0][1])
    tests = {
        "dg_vs_ridge1000": nadeau_bengio_t(fold_maes[DG], fold_maes["Plain Ridge (lam0=1000)"], ntr, nte),
        "dg_vs_ridge500": nadeau_bengio_t(fold_maes[DG], fold_maes["Ridge Tuned (lam0=500)"], ntr, nte),
        "dg_vs_matched_ridge250": nadeau_bengio_t(
            fold_maes[DG], fold_maes["Matched Ridge (lam0=250)"], ntr, nte),
        "stack_vs_rf": nadeau_bengio_t(fold_maes["Nested Adaptive Stacking (DG, ET, RF)"], fold_maes[RF], ntr, nte),
        "stack_vs_et": nadeau_bengio_t(fold_maes["Nested Adaptive Stacking (DG, ET, RF)"], fold_maes[ET], ntr, nte),
        "stack_vs_tree_stack": nadeau_bengio_t(
            fold_maes["Nested Adaptive Stacking (DG, ET, RF)"],
            fold_maes["Nested Tree-Only Stacking (ET, RF)"], ntr, nte),
    }
    print("Nadeau-Bengio corrected paired t-tests:", tests)

    # ---------------- Exp 3C: ordinal 7-grade calibration (cut-points learned inside training fold)
    def ordinal_eval(name):
        blist = banks[name]
        out = {}
        for mode in ["naive_direct", "quantile_calibrated", "variance_calibrated"]:
            gt_all, gp_all = [[] for _ in range(n_rep)], [[] for _ in range(n_rep)]
            for i, (tr, te) in enumerate(splits):
                b = blist[i]
                cuts_true = np.quantile(Y[tr].ravel(), CUM_PROBS)
                g_true = np.digitize(Y[te], cuts_true)
                P = b["P_te"]
                if mode == "naive_direct":
                    g_pred = np.digitize(P, cuts_true)
                elif mode == "quantile_calibrated":
                    g_pred = np.digitize(P, np.quantile(b["P_in"].ravel(), CUM_PROBS))
                else:
                    Yp = Y[b["prop"]]
                    mu_y, sd_y = Yp.mean(0, keepdims=True), Yp.std(0, keepdims=True)
                    mu_p, sd_p = b["P_in"].mean(0, keepdims=True), np.maximum(b["P_in"].std(0, keepdims=True), 1e-6)
                    scale = np.minimum(sd_y / sd_p, 2.5)
                    g_pred = np.digitize(mu_y + (0.65 * scale + 0.35) * (P - mu_p), cuts_true)
                gt_all[i // 5].append(g_true.ravel()); gp_all[i // 5].append(g_pred.ravel())
            mets = {k: [] for k in ["grade_mae", "exact_hit", "within1_hit", "macro_recall_7", "recall_g4", "recall_g5", "recall_g6", "recall_g5_or_6"]}
            for r in range(n_rep):
                gt, gp = np.concatenate(gt_all[r]), np.concatenate(gp_all[r])
                recs = recall_score(gt, gp, labels=list(range(7)), average=None, zero_division=0)
                mets["grade_mae"].append(np.mean(np.abs(gp - gt)))
                mets["exact_hit"].append(np.mean(gp == gt))
                mets["within1_hit"].append(np.mean(np.abs(gp - gt) <= 1))
                mets["macro_recall_7"].append(np.mean(recs))
                mets["recall_g4"].append(recs[4]); mets["recall_g5"].append(recs[5]); mets["recall_g6"].append(recs[6])
                mets["recall_g5_or_6"].append(np.mean(gp[gt >= 5] >= 5) if (gt >= 5).any() else 0.0)
            out[mode] = {k: float(np.mean(v)) for k, v in mets.items()}
        return out

    ord_rows = []
    for label, name in [("Random Forest", RF), ("Nested Adaptive Stacking", "Nested Adaptive Stacking (DG, ET, RF)")]:
        for mode, vals in ordinal_eval(name).items():
            ord_rows.append({"backbone": label, "calibration": mode, **vals})
    ord_df = pd.DataFrame(ord_rows)
    print("\n=== Exp 3C: 7-grade ordinal calibration (cut-points from inner OOF inside training fold) ===")
    print(ord_df.to_string(index=False))

    # ---------------- Exp 3B: leave-one-style-out (graphs rebuilt on the 21 training styles)
    logo_preds = {k: np.zeros_like(Y) for k in ["median", "ridge", "dg", "hyb"]}
    for tr, te in LeaveOneGroupOut().split(X, Y, groups=styles):
        logo_preds["median"][te] = median_fn(tr, te)
        logo_preds["ridge"][te] = dg_fn(1000.0, 0.0, 0.0)(tr, te)
        logo_preds["dg"][te] = dg_fn(250.0, 500.0, 80.0)(tr, te)
        logo_preds["hyb"][te] = 0.4 * logo_preds["dg"][te] + 0.6 * et_fn(tr, te)
    logo_summary = []
    for lname, key in [("LOGO Median", "median"), ("LOGO Plain Ridge(1000)", "ridge"),
                       ("LOGO Dual-Graph Linear", "dg"), ("LOGO Hybrid (DG+ET)", "hyb")]:
        lp = logo_preds[key]
        beat = sum(np.mean(np.abs(Y[styles == s] - lp[styles == s])) < np.mean(np.abs(Y[styles == s] - logo_preds["median"][styles == s]))
                   for s in np.unique(styles))
        logo_summary.append({"model": lname, "equal_beer_mae": float(np.mean(np.abs(Y - lp))),
                             "styles_beating_median": f"{beat}/{len(np.unique(styles))}"})
    print("\n=== Exp 3B: Leave-One-Style-Out ===")
    print(pd.DataFrame(logo_summary).to_string(index=False))

    df_res.to_csv(os.path.join(RES_DIR, "exp3_dual_graph_prediction.csv"), index=False)
    ord_df.to_csv(os.path.join(RES_DIR, "exp3_ordinal_calibration.csv"), index=False)
    with open(os.path.join(RES_DIR, "exp3_dual_graph_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "protocol": "5x5 repeated KFold; in-fold Spearman graphs aligned by name; split conformal "
                        "(20% of training fold held out); inner 4-fold OOF on proper-training part for "
                        "ordinal cut-points and stacking weights",
            "cv5x5": rows,
            "stacking_weights_mean": {"DG": float(W[:, 0].mean()), "ET": float(W[:, 1].mean()), "RF": float(W[:, 2].mean())},
            "tree_only_stacking_weights_mean": dict(zip(("ET", "RF"), np.mean(tree_stack_weights, axis=0).tolist())),
            "nb_tests": {k: {"t": v[0], "p": v[1]} for k, v in tests.items()},
            "logo": logo_summary,
            "ordinal_calibration": ord_rows,
        }, f, indent=2)


if __name__ == "__main__":
    main()
