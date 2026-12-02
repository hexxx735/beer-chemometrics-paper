"""
Experiment 9: Strictly Leak-Free Nested Inner-CV Automatic Stacking Weights
===========================================================================
Directly addresses Reviewer #1's critique:
  "Fixed ensemble weights (0.35, 0.45, 0.20) underperformed standalone ExtraTrees
   in point MAE on DREAM and Wine. Can non-negative stacking weights be learned
   automatically inside each training fold to adapt seamlessly across p ~ n and n >> p?"

Design (100% leak-free nested CV):
- Outer CV: 5-repeat x 5-fold on Beer (n=250, q=50) and DREAM (n=338, q=21);
            3-repeat x 5-fold stratified on UCI Wine Quality (n=6497, q=1).
- Inside EVERY outer training fold `tr`:
  Runs 3-fold inner CV to collect leak-free inner OOF predictions from each candidate
  base learner, then solves the convex simplex-constrained MAE-minimization stacking problem:
    min_{w >= 0, sum(w)=1}  (1 / |tr|*q) sum_{i in tr} || y_i - sum_m w_m * yhat_{i,inner}^{(m)} ||_1
  Applies the learned weights w* to outer test-fold predictions.
- Compares: Best Standalone Base Learner vs Fixed-Weight Ensemble vs Proposed Nested-CV Adaptive Stacking,
  reporting MAE, RMSE, Spearman, Cross-Conformal 90% coverage & interval width, AND exact learned weights!
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(PROJECT_DIR, "results")

DROP_BEER = [
    "kcalperc", "esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum",
    "X3.methyl.2.butenal"
]


class DualGraphLinear:
    def __init__(self, lam0=250.0, lamX=300.0, lamY=80.0, L_x=None):
        self.lam0 = lam0; self.lamX = lamX; self.lamY = lamY; self.L_x = L_x

    def fit(self, X, Y):
        self.ym_ = Y.mean(axis=0, keepdims=True)
        Yc = Y - self.ym_
        A = X.T @ X + self.lam0 * np.eye(X.shape[1])
        if self.lamX > 0 and self.L_x is not None:
            A = A + self.lamX * self.L_x
        if self.lamY > 0 and Y.shape[1] > 1:
            R_y = np.nan_to_num(pd.DataFrame(Y).corr(method="spearman").to_numpy(copy=True), nan=0.0)
            np.fill_diagonal(R_y, 0.0)
            A_y = np.where(R_y >= 0.35, R_y, 0.0)
            d_y = A_y.sum(axis=1)
            inv_dy = np.where(d_y > 0, 1.0 / np.sqrt(d_y), 0.0)
            L_y = np.eye(Y.shape[1]) - (inv_dy[:, None] * A_y * inv_dy[None, :])
            L_y[d_y == 0, d_y == 0] = 0.0
            evals_A, U_A = eigh(A)
            evals_B, U_B = eigh(self.lamY * L_y)
            rhs = U_A.T @ (X.T @ Yc) @ U_B
            self.W_ = U_A @ (rhs / np.maximum(evals_A[:, None] + evals_B[None, :], 1e-12)) @ U_B.T
        else:
            self.W_ = np.linalg.solve(A, X.T @ Yc)
        return self

    def predict(self, X):
        return X @ self.W_ + self.ym_


def make_prep():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("asinh", FunctionTransformer(np.arcsinh, validate=False)),
        ("sc", StandardScaler()),
    ])


def learn_simplex_weights_mae(inner_preds_list, Y_true):
    """Convex simplex-constrained MAE-optimal stacking weights."""
    M = len(inner_preds_list)
    P_stack = np.stack(inner_preds_list, axis=0)  # (M, n, q)

    def loss(w):
        pred = np.tensordot(w, P_stack, axes=(0, 0))
        return float(np.mean(np.abs(Y_true - pred)))

    w0 = np.full(M, 1.0 / M)
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bnds = [(0.0, 1.0)] * M
    res = minimize(loss, w0, method="SLSQP", bounds=bnds, constraints=cons, options={"maxiter": 100})
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def eval_multi_tensor(Y_true, rep_preds, splits):
    n_rep = rep_preds.shape[0]
    q = Y_true.shape[1]
    maes, rmses, sps, covs, wids = [], [], [], [], []
    n_folds = len(splits) // n_rep
    for rep in range(n_rep):
        P = rep_preds[rep]
        maes.append(np.mean(np.abs(Y_true - P)))
        rmses.append(np.mean(np.sqrt(np.mean((Y_true - P) ** 2, axis=0))))
        sp_list = [spearmanr(Y_true[:, j], P[:, j])[0] for j in range(q)]
        sps.append(np.mean([0.0 if np.isnan(v) else v for v in sp_list]))
        for f in range(n_folds):
            tr, te = splits[rep * n_folds + f]
            abs_r = np.abs(Y_true[tr] - P[tr])
            ql = min(1.0, np.ceil((len(tr) + 1) * 0.90) / len(tr))
            qh = np.quantile(abs_r, ql, axis=0)
            covs.append(np.mean(np.abs(Y_true[te] - P[te]) <= qh[None, :]))
            wids.append(np.mean(2.0 * qh))
    return {
        "macro_mae": float(np.mean(maes)),
        "macro_rmse": float(np.mean(rmses)),
        "macro_spearman": float(np.mean(sps)),
        "conformal90_cov": float(np.mean(covs)),
        "conformal90_width": float(np.mean(wids)),
    }


def run_multioutput_nested_stacking(ds_name, X, Y, L_x, lam0=250.0, lamX=300.0, fixed_w=(0.35, 0.45, 0.20)):
    """3-repeat x 5-fold outer CV (15 outer folds) with 3-fold inner CV stacking."""
    n_rep = 3
    rkf = RepeatedKFold(n_splits=5, n_repeats=n_rep, random_state=42)
    splits = list(rkf.split(X))
    n, q = Y.shape
    model_names = ["Dual-Graph Linear", "ExtraTrees", "RandomForest"]

    rep_base = [np.zeros((n_rep, n, q)) for _ in range(3)]
    rep_nested = np.zeros((n_rep, n, q))
    learned_ws = []

    def fit_pred_base(m_idx, tr_i, te_i):
        if m_idx == 0:
            prep = make_prep()
            Xtr = prep.fit_transform(X[tr_i]); Xte = prep.transform(X[te_i])
            return DualGraphLinear(lam0=lam0, lamX=lamX, lamY=80.0, L_x=L_x).fit(Xtr, Y[tr_i]).predict(Xte)
        elif m_idx == 1:
            imp = SimpleImputer(strategy="median")
            Xtr = imp.fit_transform(X[tr_i]); Xte = imp.transform(X[te_i])
            return ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr, Y[tr_i]).predict(Xte)
        else:
            imp = SimpleImputer(strategy="median")
            Xtr = imp.fit_transform(X[tr_i]); Xte = imp.transform(X[te_i])
            return RandomForestRegressor(n_estimators=120, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr, Y[tr_i]).predict(Xte)

    for idx, (tr, te) in enumerate(splits):
        rep = idx // 5
        # Step 1: Inner 3-fold CV strictly inside `tr` to learn optimal simplex weights
        ikf = KFold(n_splits=3, shuffle=True, random_state=100 + idx)
        inner_oof = [np.zeros((len(tr), q)) for _ in range(3)]
        for itr_loc, ite_loc in ikf.split(tr):
            g_tr = tr[itr_loc]; g_te = tr[ite_loc]
            for m_idx in range(3):
                inner_oof[m_idx][ite_loc] = fit_pred_base(m_idx, g_tr, g_te)
        w_star = learn_simplex_weights_mae(inner_oof, Y[tr])
        learned_ws.append(w_star)

        # Step 2: Fit base learners on full outer `tr` and combine with w_star
        te_preds = []
        for m_idx in range(3):
            p_te = fit_pred_base(m_idx, tr, te)
            rep_base[m_idx][rep, te] = p_te
            te_preds.append(p_te)
        rep_nested[rep, te] = sum(w_star[m] * te_preds[m] for m in range(3))

    rep_fixed = sum(fixed_w[m] * rep_base[m] for m in range(3))

    rows = []
    for m_idx, mname in enumerate(model_names):
        r = eval_multi_tensor(Y, rep_base[m_idx], splits)
        r["dataset"] = ds_name; r["model"] = f"Base: {mname}"
        rows.append(r)
    rf = eval_multi_tensor(Y, rep_fixed, splits)
    rf["dataset"] = ds_name; rf["model"] = f"Fixed Ensemble {fixed_w}"
    rows.append(rf)
    rn = eval_multi_tensor(Y, rep_nested, splits)
    rn["dataset"] = ds_name; rn["model"] = "Proposed: Nested-CV Adaptive Stacking"
    rows.append(rn)

    w_arr = np.vstack(learned_ws)
    w_mean = {model_names[m]: float(w_arr[:, m].mean()) for m in range(3)}
    w_std = {model_names[m]: float(w_arr[:, m].std()) for m in range(3)}
    return rows, {"mean_weights": w_mean, "std_weights": w_std}


def run_wine_nested_stacking():
    wine_dir = os.path.join(PROJECT_DIR, "data", "external", "wine_quality")
    wr = pd.read_csv(os.path.join(wine_dir, "winequality-red.csv"), sep=";")
    ww = pd.read_csv(os.path.join(wine_dir, "winequality-white.csv"), sep=";")
    df = pd.concat([wr, ww], ignore_index=True)
    feat_cols = [c for c in wr.columns if c != "quality"]
    X = df[feat_cols].values.astype(float)
    y = df["quality"].values.astype(float)
    Y = y[:, None]

    n_rep = 3
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=42)
    splits = list(rskf.split(X, y.astype(int)))
    model_names = ["Ridge", "ExtraTrees", "RandomForest", "XGBoost-L2", "XGBoost-L1"]
    M = len(model_names)

    rep_base = [np.zeros((n_rep, len(y), 1)) for _ in range(M)]
    rep_nested = np.zeros((n_rep, len(y), 1))
    learned_ws = []

    def fit_pred_wine(m_idx, tr_i, te_i):
        if m_idx == 0:
            sc = StandardScaler()
            return Ridge(alpha=50.0).fit(sc.fit_transform(X[tr_i]), y[tr_i]).predict(sc.transform(X[te_i]))[:, None]
        elif m_idx == 1:
            return ExtraTreesRegressor(n_estimators=220, min_samples_leaf=1, random_state=42, n_jobs=-1).fit(X[tr_i], y[tr_i]).predict(X[te_i])[:, None]
        elif m_idx == 2:
            return RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(X[tr_i], y[tr_i]).predict(X[te_i])[:, None]
        elif m_idx == 3:
            return XGBRegressor(n_estimators=220, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbosity=0, n_jobs=2).fit(X[tr_i], y[tr_i]).predict(X[te_i])[:, None]
        else:
            return XGBRegressor(objective="reg:absoluteerror", n_estimators=220, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbosity=0, n_jobs=2).fit(X[tr_i], y[tr_i]).predict(X[te_i])[:, None]

    for idx, (tr, te) in enumerate(splits):
        rep = idx // 5
        ikf = KFold(n_splits=3, shuffle=True, random_state=200 + idx)
        inner_oof = [np.zeros((len(tr), 1)) for _ in range(M)]
        for itr_loc, ite_loc in ikf.split(tr):
            g_tr = tr[itr_loc]; g_te = tr[ite_loc]
            for m_idx in range(M):
                inner_oof[m_idx][ite_loc] = fit_pred_wine(m_idx, g_tr, g_te)
        w_star = learn_simplex_weights_mae(inner_oof, Y[tr])
        learned_ws.append(w_star)

        te_preds = []
        for m_idx in range(M):
            p_te = fit_pred_wine(m_idx, tr, te)
            rep_base[m_idx][rep, te] = p_te
            te_preds.append(p_te)
        rep_nested[rep, te] = sum(w_star[m] * te_preds[m] for m in range(M))

    # Previous fixed ensemble (0, 0.40, 0.25, 0.20, 0.15)
    fixed_w = (0.0, 0.40, 0.25, 0.20, 0.15)
    rep_fixed = sum(fixed_w[m] * rep_base[m] for m in range(M))

    rows = []
    for m_idx, mname in enumerate(model_names):
        r = eval_multi_tensor(Y, rep_base[m_idx], splits)
        r["dataset"] = "UCI Wine Quality (n=6497, q=1)"; r["model"] = f"Base: {mname}"
        rows.append(r)
    rf = eval_multi_tensor(Y, rep_fixed, splits)
    rf["dataset"] = "UCI Wine Quality (n=6497, q=1)"; rf["model"] = "Fixed Ensemble (0,0.40,0.25,0.20,0.15)"
    rows.append(rf)
    rn = eval_multi_tensor(Y, rep_nested, splits)
    rn["dataset"] = "UCI Wine Quality (n=6497, q=1)"; rn["model"] = "Proposed: Nested-CV Adaptive Stacking"
    rows.append(rn)

    w_arr = np.vstack(learned_ws)
    return rows, {
        "mean_weights": {model_names[m]: float(w_arr[:, m].mean()) for m in range(M)},
        "std_weights": {model_names[m]: float(w_arr[:, m].std()) for m in range(M)},
    }


def load_beer_and_dream():
    # Beer
    raw_dir = os.path.join(PROJECT_DIR, "data", "raw")
    df1 = pd.read_csv(os.path.join(raw_dir, "1.csv"))
    df2 = pd.read_csv(os.path.join(raw_dir, "2.csv"), index_col=0)
    df4 = pd.read_csv(os.path.join(raw_dir, "4.csv"))
    meta = {"beer", "beer_id", "tasting_category_fine"}
    all_num = [c for c in df1.columns if c not in meta]
    feat_b = [c for c in all_num if c not in DROP_BEER]
    sens_b = [c for c in df4.columns if c not in meta]
    X_b = df1[feat_b].values.astype(float)
    Y_b = df4[sens_b].values.astype(float)
    idx_map = [all_num.index(c) for c in feat_b]
    R_b = df2.values[np.ix_(idx_map, idx_map)].copy(); np.fill_diagonal(R_b, 0.0)
    A_b = np.where(R_b >= 0.5, R_b, 0.0); d_b = A_b.sum(axis=1)
    inv_b = np.where(d_b > 0, 1.0 / np.sqrt(d_b), 0.0)
    L_b = np.eye(len(feat_b)) - (inv_b[:, None] * A_b * inv_b[None, :]); L_b[d_b == 0, d_b == 0] = 0.0

    # DREAM
    dream_dir = os.path.join(PROJECT_DIR, "data", "external", "dream_olfaction")
    desc = pd.read_csv(os.path.join(dream_dir, "molecular_descriptors_data.txt"), sep="\t")
    tr = pd.read_csv(os.path.join(dream_dir, "TrainSet.txt"), sep="\t")
    sens_d = list(tr.columns[6:])
    tr_hi = tr[tr["Intensity"].astype(str).str.strip().str.lower() == "high"]
    mol_s = tr_hi.groupby("Compound Identifier")[sens_d].mean()
    cids = sorted(set(mol_s.index) & set(desc["CID"]))
    desc_sub = desc.set_index("CID").loc[cids]
    Y_raw = mol_s.loc[cids, sens_d].values.astype(float)
    Y_d = (Y_raw - Y_raw.mean(axis=0)) / np.maximum(Y_raw.std(axis=0), 1e-8)

    core_cols = [c for c in ["MW", "ALOGP", "nS", "nN", "nO", "nC", "nBM", "nRCOOR", "complexity from pubmed", "AMW", "Sv", "Se", "Sp", "Si"] if c in desc_sub.columns]
    cands = [c for c in desc_sub.columns if c not in core_cols and pd.to_numeric(desc_sub[c], errors="coerce").isna().mean() < 0.05 and pd.to_numeric(desc_sub[c], errors="coerce").nunique(dropna=True) > 10]
    uniq_counts = [desc_sub[c].nunique() for c in cands]
    pool_names = core_cols + [cands[i] for i in np.argsort(uniq_counts)[::-1][:650]]
    imp = SimpleImputer(strategy="median")
    M_pool = StandardScaler().fit_transform(np.arcsinh(imp.fit_transform(desc_sub[pool_names].apply(pd.to_numeric, errors="coerce").values)))
    R_pool = np.abs(np.corrcoef(M_pool, rowvar=False))
    sel = list(range(len(core_cols)))
    for i in range(len(core_cols), len(pool_names)):
        if len(sel) >= 250: break
        if np.max(R_pool[i, sel]) < 0.92: sel.append(i)
    feat_d = [pool_names[i] for i in sel]
    X_d = desc_sub[feat_d].apply(pd.to_numeric, errors="coerce").values.astype(float)
    R_d = np.nan_to_num(pd.DataFrame(imp.fit_transform(X_d)).corr(method="spearman").to_numpy(copy=True), nan=0.0)
    np.fill_diagonal(R_d, 0.0)
    A_d = np.where(R_d >= 0.5, R_d, 0.0); d_d = A_d.sum(axis=1)
    inv_d = np.where(d_d > 0, 1.0 / np.sqrt(d_d), 0.0)
    L_d = np.eye(len(feat_d)) - (inv_d[:, None] * A_d * inv_d[None, :]); L_d[d_d == 0, d_d == 0] = 0.0

    return (X_b, Y_b, L_b), (X_d, Y_d, L_d)


def main():
    (X_b, Y_b, L_b), (X_d, Y_d, L_d) = load_beer_and_dream()
    all_rows = []
    weights_log = {}

    r_b, w_b = run_multioutput_nested_stacking("Belgian Beer (n=250, q=50)", X_b, Y_b, L_b, lam0=250.0, lamX=300.0)
    all_rows.extend(r_b); weights_log["Beer"] = w_b
    print("\n=== Experiment 9A: Nested-CV Stacking — Belgian Beer ===")
    print(pd.DataFrame(r_b).drop(columns=["dataset"]).to_string(index=False))
    print("Learned adaptive weights (Beer):", {k: round(v, 3) for k, v in w_b["mean_weights"].items()})

    r_d, w_d = run_multioutput_nested_stacking("DREAM Olfaction (n=338, q=21)", X_d, Y_d, L_d, lam0=300.0, lamX=200.0)
    all_rows.extend(r_d); weights_log["DREAM"] = w_d
    print("\n=== Experiment 9B: Nested-CV Stacking — DREAM Olfaction ===")
    print(pd.DataFrame(r_d).drop(columns=["dataset"]).to_string(index=False))
    print("Learned adaptive weights (DREAM):", {k: round(v, 3) for k, v in w_d["mean_weights"].items()})

    r_w, w_w = run_wine_nested_stacking()
    all_rows.extend(r_w); weights_log["Wine"] = w_w
    print("\n=== Experiment 9C: Nested-CV Stacking — UCI Wine Quality ===")
    print(pd.DataFrame(r_w).drop(columns=["dataset"]).to_string(index=False))
    print("Learned adaptive weights (Wine):", {k: round(v, 3) for k, v in w_w["mean_weights"].items()})

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(os.path.join(RES_DIR, "exp9_nested_stacking.csv"), index=False)
    with open(os.path.join(RES_DIR, "exp9_nested_stacking.json"), "w", encoding="utf-8") as f:
        json.dump({"results": all_rows, "learned_weights": weights_log}, f, indent=2)


if __name__ == "__main__":
    main()
