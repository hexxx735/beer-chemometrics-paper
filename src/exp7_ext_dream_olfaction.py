"""
Experiment 7: External Benchmark Validation 2 — DREAM Olfaction (Keller et al., Science 2017)
==============================================================================================
High-dimensional small-sample multi-output chemical-sensory benchmark (direct twin of Belgian Beer):
- n = 338 odorant molecules (official DREAM TrainSet, high-intensity panel means across 49 subjects)
- p = 250 non-redundant Dragon physicochemical & functional-group descriptors (unsupervised filtering:
  NA < 5%, non-constant, exact constitutional/physicochemical core + deduplicated |r| < 0.95 top-variance)
- q = 21 correlated, heavily right-skewed human olfactory sensory ratings (VALENCE, INTENSITY,
  FRUIT, SWEET, FLOWER, GARLIC, DECAYED, SWEATY, FISH, BURNT, CHEMICAL, etc.)
- 6 chemical structural classes (Sulfur, Nitrogen, Ester, Aromatic-O, Aliphatic-O, Hydrocarbon) acting
  as natural structural confounders (analog of beer style confounding).

Validates ALL 4 core Route A pillars strictly leak-free:
- Exp 7A (Skewness-Aware L1 Malodor Proxy): Tests L1 vs L2 loss on heavily right-skewed malodor
  targets (`GARLIC` skew=4.10, `DECAYED` skew=2.97, `SWEATY` skew=2.20, `FISH` skew=3.35) + Conformal 90% UQ.
- Exp 7B (Dual-Graph Multi-Output Prediction + Ordinal Tail Calibration + Conformal 90% UQ):
  Solves Dual-Graph Sylvester regression (descriptor graph L_X + 21-sensory graph L_Y) + ExtraTrees/RF
  ensemble across all 21 sensory dimensions (5x5 CV) + Leave-One-ChemClass-Out (LOCO) + 7-grade
  severe-imbalance ordinal calibration (fixing extreme tail recall).
- Exp 7C (Semi-Synthetic Oracle + Chemical-Class Deconfounded Module Attribution):
  30-trial oracle on REAL 250-dim Dragon descriptor covariance + 6 structural classes (Marginal Spearman
  vs Plain Ridge vs ExtraTrees vs Deconfounded DML + Size-Normalized Module Stability) + real 21-target
  driver disentanglement.
- Exp 7D (Sparse Manifold & Conformal-Safe Counterfactual Editing — SM-CSCE):
  Edits 40 unpleasant odorants (VALENCE < 35) toward Pleasant/Fruity/Sweet space (VALENCE >= 55) under
  hard constitutional safety bounds (nS, nN non-increase) + selective L1 malodor guard across sparsity
  budgets k in {5, 10, 20, 40, 250} vs Dense Gaussian Copula & Dense Prototype Shift.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.stats import spearmanr, norm, t as t_dist
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import RepeatedKFold, LeaveOneGroupOut, KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, recall_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DREAM_DIR = os.path.join(PROJECT_DIR, "data", "external", "dream_olfaction")
RES_DIR = os.path.join(PROJECT_DIR, "results")


def load_dream_data(target_p=250):
    desc = pd.read_csv(os.path.join(DREAM_DIR, "molecular_descriptors_data.txt"), sep="\t")
    tr = pd.read_csv(os.path.join(DREAM_DIR, "TrainSet.txt"), sep="\t")

    sens_21 = list(tr.columns[6:])
    tr_hi = tr[tr["Intensity"].astype(str).str.strip().str.lower() == "high"]
    mol_sens = tr_hi.groupby("Compound Identifier")[sens_21].mean()

    common_cids = sorted(set(mol_sens.index) & set(desc["CID"]))
    desc_sub = desc.set_index("CID").loc[common_cids].copy()
    Y_raw = mol_sens.loc[common_cids, sens_21].values.astype(float)

    # Standardize Y per column (matching 4.csv scale) while keeping raw Y_raw for valence/malodor checks
    Y_std = (Y_raw - Y_raw.mean(axis=0)) / np.maximum(Y_raw.std(axis=0), 1e-8)

    # Define 6 objective chemical structural classes from Dragon constitutional counts (zero target leakage)
    def assign_chem_class(row):
        if row.get("nS", 0) > 0:
            return "Sulfur"
        if row.get("nN", 0) > 0:
            return "Nitrogen"
        if row.get("nRCOOR", 0) > 0:
            return "Ester"
        if row.get("nO", 0) > 0 and row.get("nBM", 0) >= 6:
            return "Aromatic_O"
        if row.get("nO", 0) > 0:
            return "Aliphatic_O"
        return "Hydrocarbon_Other"

    chem_classes = np.array([assign_chem_class(desc_sub.iloc[i]) for i in range(len(desc_sub))])

    # Unsupervised selection of p=250 clean, informative, non-duplicate Dragon descriptors
    # Always preserve interpretable constitutional/physicochemical core columns first
    core_cols = [c for c in ["MW", "ALOGP", "nS", "nN", "nO", "nC", "nBM", "nRCOOR", "complexity from pubmed", "AMW", "Sv", "Se", "Sp", "Si"] if c in desc_sub.columns]
    # Filter clean numeric candidates
    cands = []
    for c in desc_sub.columns:
        if c in core_cols:
            continue
        col = pd.to_numeric(desc_sub[c], errors="coerce")
        if col.isna().mean() < 0.05 and col.nunique(dropna=True) > 10:
            cands.append(c)

    # Deduplicate near-identical descriptors (|r| > 0.92) greedily by IQR/std rank (strictly unsupervised!)
    imp = SimpleImputer(strategy="median")
    df_c = desc_sub[core_cols + cands].apply(pd.to_numeric, errors="coerce")
    M = imp.fit_transform(df_c.values)
    M_as = np.arcsinh(M)
    M_z = StandardScaler().fit_transform(M_as)
    # Compute correlation matrix among candidate pool (take top 600 by nonzero entropy/unique count first for speed)
    uniq_counts = [df_c[c].nunique() for c in cands]
    top_pool_idx = np.argsort(uniq_counts)[::-1][:650]
    pool_names = core_cols + [cands[i] for i in top_pool_idx]
    M_pool = StandardScaler().fit_transform(np.arcsinh(imp.fit_transform(desc_sub[pool_names].apply(pd.to_numeric, errors="coerce").values)))
    R_pool = np.abs(np.corrcoef(M_pool, rowvar=False))

    selected_local = list(range(len(core_cols)))
    for idx in range(len(core_cols), len(pool_names)):
        if len(selected_local) >= target_p:
            break
        if np.max(R_pool[idx, selected_local]) < 0.92:
            selected_local.append(idx)
    feat_names = [pool_names[i] for i in selected_local]
    X_raw = desc_sub[feat_names].apply(pd.to_numeric, errors="coerce").values.astype(float)

    # Compute unsupervised Spearman descriptor graph L_X and training-only / global sensory graph L_Y
    X_imp = SimpleImputer(strategy="median").fit_transform(X_raw)
    R_x = pd.DataFrame(X_imp).corr(method="spearman").to_numpy(copy=True)
    R_x = np.nan_to_num(R_x, nan=0.0)
    np.fill_diagonal(R_x, 0.0)
    A_x = np.where(R_x >= 0.5, R_x, 0.0)
    d_x = A_x.sum(axis=1)
    inv_dx = np.where(d_x > 0, 1.0 / np.sqrt(d_x), 0.0)
    L_x = np.eye(len(feat_names)) - (inv_dx[:, None] * A_x * inv_dx[None, :])
    L_x[d_x == 0, d_x == 0] = 0.0

    # Co-expression clusters at |rho| >= 0.70
    G = nx.Graph()
    G.add_nodes_from(range(len(feat_names)))
    for i in range(len(feat_names)):
        for j in range(i + 1, len(feat_names)):
            if abs(R_x[i, j]) >= 0.70:
                G.add_edge(i, j)
    comps = [sorted(list(c)) for c in nx.connected_components(G)]
    node_to_mod = {nd: mid for mid, comp in enumerate(comps) for nd in comp}

    return X_raw, Y_raw, Y_std, chem_classes, feat_names, sens_21, L_x, comps, node_to_mod


def compute_L_y_fold(Y_tr):
    R_y = pd.DataFrame(Y_tr).corr(method="spearman").to_numpy(copy=True)
    R_y = np.nan_to_num(R_y, nan=0.0)
    np.fill_diagonal(R_y, 0.0)
    A_y = np.where(R_y >= 0.35, R_y, 0.0)
    d_y = A_y.sum(axis=1)
    inv_dy = np.where(d_y > 0, 1.0 / np.sqrt(d_y), 0.0)
    L_y = np.eye(Y_tr.shape[1]) - (inv_dy[:, None] * A_y * inv_dy[None, :])
    L_y[d_y == 0, d_y == 0] = 0.0
    return L_y


class DualGraphMultiTask:
    def __init__(self, lam0=300.0, lamX=0.0, lamY=0.0, L_x=None, L_y=None):
        self.lam0 = lam0; self.lamX = lamX; self.lamY = lamY; self.L_x = L_x; self.L_y = L_y

    def fit(self, X, Y):
        self.ym_ = Y.mean(axis=0, keepdims=True)
        Yc = Y - self.ym_
        A = X.T @ X + self.lam0 * np.eye(X.shape[1])
        if self.lamX > 0 and self.L_x is not None:
            A = A + self.lamX * self.L_x
        if self.lamY > 0 and self.L_y is not None:
            evals_A, U_A = eigh(A)
            evals_B, U_B = eigh(self.lamY * self.L_y)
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


def run_exp7a_skewed_malodor(X_raw, Y_std, sens_21):
    """Test skewness-aware L1 (XGB-L1) vs L2 Ridge vs Training Median on 4 heavily skewed malodor targets."""
    mal_targets = ["GARLIC", "DECAYED", "SWEATY", "FISH"]
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    splits = list(rkf.split(X_raw))

    rows = []
    for tname in mal_targets:
        y = Y_std[:, sens_21.index(tname)]
        # Evaluate Median, Ridge(L2), RF(L2), XGB-L1
        for mname in ["Training Median", "Ridge (L2)", "RandomForest (L2)", "Proposed: XGB-L1"]:
            rep_p = np.zeros((5, len(y)))
            for idx, (tr, te) in enumerate(splits):
                rep = idx // 5
                if mname == "Training Median":
                    rep_p[rep, te] = np.median(y[tr])
                elif mname == "Ridge (L2)":
                    prep = make_prep()
                    Xtr = prep.fit_transform(X_raw[tr]); Xte = prep.transform(X_raw[te])
                    rep_p[rep, te] = Ridge(alpha=500.0).fit(Xtr, y[tr]).predict(Xte)
                elif mname == "RandomForest (L2)":
                    imp = SimpleImputer(strategy="median")
                    Xtr = imp.fit_transform(X_raw[tr]); Xte = imp.transform(X_raw[te])
                    rep_p[rep, te] = RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(Xtr, y[tr]).predict(Xte)
                else:
                    imp = SimpleImputer(strategy="median")
                    Xtr = imp.fit_transform(X_raw[tr]); Xte = imp.transform(X_raw[te])
                    rep_p[rep, te] = XGBRegressor(
                        objective="reg:absoluteerror", n_estimators=120, max_depth=3, learning_rate=0.04,
                        subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, reg_alpha=1.0,
                        random_state=42, verbosity=0, n_jobs=1
                    ).fit(Xtr, y[tr]).predict(Xte)
            maes = [mean_absolute_error(y, rep_p[r]) for r in range(5)]
            sps = [spearmanr(y, rep_p[r])[0] for r in range(5)]
            sps = [0.0 if np.isnan(v) else v for v in sps]
            # Conformal 90% one-sided upper bound
            covs, margins = [], []
            for r in range(5):
                for f in range(5):
                    tr, te = splits[r * 5 + f]
                    cal = y[tr] - rep_p[r, tr]
                    q90 = np.quantile(cal, min(1.0, np.ceil((len(cal) + 1) * 0.90) / len(cal)))
                    covs.append(np.mean(y[te] <= rep_p[r, te] + q90))
                    margins.append(q90)
            rows.append({
                "target": tname,
                "model": mname,
                "mae": float(np.mean(maes)),
                "spearman": float(np.mean(sps)),
                "cp90_cov": float(np.mean(covs)),
                "cp90_margin": float(np.mean(margins)),
            })
    df_a = pd.DataFrame(rows)
    agg = df_a.groupby("model", as_index=False)[["mae", "spearman", "cp90_cov", "cp90_margin"]].mean().sort_values("mae")
    return df_a, agg


def run_exp7b_multioutput_ordinal_conformal(X_raw, Y_std, chem_classes, L_x):
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    splits = list(rkf.split(X_raw))

    def eval_multi(name, fold_fn):
        rep_p = np.zeros((5, X_raw.shape[0], Y_std.shape[1]))
        for idx, (tr, te) in enumerate(splits):
            rep_p[idx // 5, te] = fold_fn(tr, te)
        maes, rmses, sps, covs, wids = [], [], [], [], []
        for rep in range(5):
            P = rep_p[rep]
            maes.append(np.mean(np.abs(Y_std - P)))
            rmses.append(np.mean(np.sqrt(np.mean((Y_std - P) ** 2, axis=0))))
            sp_c = [spearmanr(Y_std[:, j], P[:, j])[0] for j in range(Y_std.shape[1])]
            sps.append(np.mean([0.0 if np.isnan(v) else v for v in sp_c]))
            for f in range(5):
                tr, te = splits[rep * 5 + f]
                abs_r = np.abs(Y_std[tr] - P[tr])
                ql = min(1.0, np.ceil((len(tr) + 1) * 0.90) / len(tr))
                qh = np.quantile(abs_r, ql, axis=0)
                covs.append(np.mean(np.abs(Y_std[te] - P[te]) <= qh[None, :]))
                wids.append(np.mean(2.0 * qh))
        return {
            "model": name,
            "macro_mae": float(np.mean(maes)),
            "macro_rmse": float(np.mean(rmses)),
            "macro_spearman": float(np.mean(sps)),
            "conformal90_cov": float(np.mean(covs)),
            "conformal90_width": float(np.mean(wids)),
        }, rep_p

    res = []
    pbank = {}
    r, p = eval_multi("Baseline: Training Median", lambda tr, te: np.tile(np.median(Y_std[tr], axis=0), (len(te), 1)))
    res.append(r); pbank["med"] = p

    def dg_fn(tr, te, l0, lx, ly):
        prep = make_prep()
        Xtr = prep.fit_transform(X_raw[tr]); Xte = prep.transform(X_raw[te])
        Ly_tr = compute_L_y_fold(Y_std[tr]) if ly > 0 else None
        return DualGraphMultiTask(lam0=l0, lamX=lx, lamY=ly, L_x=L_x, L_y=Ly_tr).fit(Xtr, Y_std[tr]).predict(Xte)

    for nm, l0, lx, ly in [
        ("Plain Ridge (lam0=500)", 500.0, 0.0, 0.0),
        ("Sensory-Graph G_Y only", 500.0, 0.0, 80.0),
        ("Dual-Graph (G_X + G_Y)", 300.0, 200.0, 80.0),
    ]:
        r, p = eval_multi(nm, lambda tr, te, l0=l0, lx=lx, ly=ly: dg_fn(tr, te, l0, lx, ly))
        res.append(r); pbank[nm] = p

    def pls_fn(tr, te):
        prep = make_prep()
        Xtr = prep.fit_transform(X_raw[tr]); Xte = prep.transform(X_raw[te])
        return PLSRegression(n_components=10).fit(Xtr, Y_std[tr]).predict(Xte)
    r, p = eval_multi("Chemometrics Baseline: PLS-R(10)", pls_fn)
    res.append(r); pbank["pls"] = p

    def rf_fn(tr, te):
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X_raw[tr]); Xte = imp.transform(X_raw[te])
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr, Y_std[tr]).predict(Xte)
    r, p = eval_multi("Multi-Output RF (150)", rf_fn)
    res.append(r); pbank["rf"] = p

    def et_fn(tr, te):
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X_raw[tr]); Xte = imp.transform(X_raw[te])
        return ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr, Y_std[tr]).predict(Xte)
    r, p = eval_multi("ExtraTrees Multi-Output (250)", et_fn)
    res.append(r); pbank["et"] = p

    # Proposed Ensemble: Dual-Graph + ExtraTrees + RF
    p_ens = 0.35 * pbank["Dual-Graph (G_X + G_Y)"] + 0.45 * pbank["et"] + 0.20 * pbank["rf"]
    maes, rmses, sps, covs, wids = [], [], [], [], []
    for rep in range(5):
        P = p_ens[rep]
        maes.append(np.mean(np.abs(Y_std - P)))
        rmses.append(np.mean(np.sqrt(np.mean((Y_std - P) ** 2, axis=0))))
        sp_c = [spearmanr(Y_std[:, j], P[:, j])[0] for j in range(Y_std.shape[1])]
        sps.append(np.mean([0.0 if np.isnan(v) else v for v in sp_c]))
        for f in range(5):
            tr, te = splits[rep * 5 + f]
            abs_r = np.abs(Y_std[tr] - P[tr])
            ql = min(1.0, np.ceil((len(tr) + 1) * 0.90) / len(tr))
            qh = np.quantile(abs_r, ql, axis=0)
            covs.append(np.mean(np.abs(Y_std[te] - P[te]) <= qh[None, :]))
            wids.append(np.mean(2.0 * qh))
    res.append({
        "model": "Proposed Ensemble: Dual-Graph + ET + RF",
        "macro_mae": float(np.mean(maes)),
        "macro_rmse": float(np.mean(rmses)),
        "macro_spearman": float(np.mean(sps)),
        "conformal90_cov": float(np.mean(covs)),
        "conformal90_width": float(np.mean(wids)),
    })

    # Severe-Imbalance 7-Grade Ordinal Tail Calibration (same exact rarity quantiles as Beer)
    cum_probs = [0.3977, 0.6602, 0.8338, 0.9484, 0.9912, 0.9992]
    true_cuts = np.quantile(Y_std.ravel(), cum_probs)
    G_true = np.digitize(Y_std, true_cuts)

    G_naive = np.digitize(p_ens, true_cuts)
    G_qcal = np.zeros_like(G_naive)
    for rep in range(5):
        P = p_ens[rep]
        for f in range(5):
            tr, te = splits[rep * 5 + f]
            tr_cuts_p = np.quantile(P[tr].ravel(), cum_probs)
            G_qcal[rep, te] = np.digitize(P[te], tr_cuts_p)

    ord_rows = []
    for cname, Gp in [("naive_direct", G_naive), ("quantile_calibrated", G_qcal)]:
        ex, w1, mr, r4, r56 = [], [], [], [], []
        for rep in range(5):
            gp, gt = Gp[rep].ravel(), G_true.ravel()
            ex.append(np.mean(gp == gt))
            w1.append(np.mean(np.abs(gp - gt) <= 1))
            recs = recall_score(gt, gp, labels=list(range(7)), average=None, zero_division=0)
            mr.append(np.mean(recs))
            r4.append(recs[4])
            r56.append(np.mean(gp[gt >= 5] >= 5))
        ord_rows.append({
            "calibration": cname,
            "exact_hit": float(np.mean(ex)),
            "within1_hit": float(np.mean(w1)),
            "macro_recall_7": float(np.mean(mr)),
            "recall_g4": float(np.mean(r4)),
            "recall_g5_or_6": float(np.mean(r56)),
        })

    # Leave-One-Chemical-Class-Out (LOCO, 6 unseen structural classes)
    logo = LeaveOneGroupOut()
    lp_med = np.zeros_like(Y_std)
    lp_ridge = np.zeros_like(Y_std)
    lp_ens = np.zeros_like(Y_std)
    for tr, te in logo.split(X_raw, Y_std, groups=chem_classes):
        lp_med[te] = np.median(Y_std[tr], axis=0)
        prep = make_prep()
        Xtr_s = prep.fit_transform(X_raw[tr]); Xte_s = prep.transform(X_raw[te])
        lp_ridge[te] = DualGraphMultiTask(lam0=500.0).fit(Xtr_s, Y_std[tr]).predict(Xte_s)
        dg_p = DualGraphMultiTask(lam0=300.0, lamX=200.0, lamY=80.0, L_x=L_x, L_y=compute_L_y_fold(Y_std[tr])).fit(Xtr_s, Y_std[tr]).predict(Xte_s)
        imp = SimpleImputer(strategy="median")
        Xtr_r = imp.fit_transform(X_raw[tr]); Xte_r = imp.transform(X_raw[te])
        et_p = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr_r, Y_std[tr]).predict(Xte_r)
        lp_ens[te] = 0.40 * dg_p + 0.60 * et_p

    loco_res = {
        "LOCO_Median_MAE": float(np.mean(np.abs(Y_std - lp_med))),
        "LOCO_PlainRidge_MAE": float(np.mean(np.abs(Y_std - lp_ridge))),
        "LOCO_ProposedHybrid_MAE": float(np.mean(np.abs(Y_std - lp_ens))),
    }
    return pd.DataFrame(res).sort_values("macro_mae").reset_index(drop=True), pd.DataFrame(ord_rows), loco_res


def run_exp7c_oracle_and_deconfounding(X_raw, Y_std, chem_classes, L_x, comps, node_to_mod):
    X_s = make_prep().fit_transform(X_raw)
    n, p = X_s.shape
    rng = np.random.default_rng(2026)

    def class_orth(X_in, y_in, cls):
        Xo, yo = X_in.copy(), y_in.copy()
        gx, gy = X_in.mean(axis=0), y_in.mean(axis=0)
        for c in np.unique(cls):
            m = (cls == c)
            sh = m.sum() / (m.sum() + 2.0)
            Xo[m] -= sh * X_in[m].mean(axis=0) + (1.0 - sh) * gx
            yo[m] -= sh * y_in[m].mean(axis=0) + (1.0 - sh) * gy
        return Xo, yo

    multi_mods = [mid for mid, comp in enumerate(comps) if len(comp) >= 2]
    single_mods = [mid for mid, comp in enumerate(comps) if len(comp) == 1]
    uniq_cls = np.unique(chem_classes)

    methods = [
        "1. Marginal Spearman",
        "2. Plain Ridge",
        "3. ExtraTrees Imp.",
        "4. Deconfounded DML Ridge",
        "5. Proposed: Deconf + Size-Norm Module",
    ]
    rec = {m: {"prec3": [], "mod_prec3": [], "mod_fdr3": []} for m in methods}

    for trial in range(30):
        ch_m = rng.choice(multi_mods, size=min(3, len(multi_mods)), replace=False)
        ch_s = rng.choice(single_mods, size=5 - len(ch_m), replace=False)
        true_mods = set(ch_m.tolist() + ch_s.tolist())
        true_nodes = [int(rng.choice(comps[mid])) for mid in true_mods]
        true_set = set(true_nodes)

        beta = np.zeros(p)
        beta[true_nodes] = rng.choice([-1.0, 1.0], size=len(true_nodes)) * rng.uniform(0.55, 0.90, size=len(true_nodes))
        sig = X_s @ beta
        sig = sig / (np.std(sig) + 1e-8)
        c_eff_map = {c: rng.normal(0.0, 1.5) for c in uniq_cls}
        c_eff = np.array([c_eff_map[c] for c in chem_classes])
        ys = sig + 1.2 * c_eff + rng.normal(0.0, 0.65, size=n)

        def eval_rank(n_sc, m_sc=None):
            t3 = set(np.argsort(n_sc)[::-1][:3].tolist())
            pr3 = len(t3 & true_set) / 3.0
            if m_sc is None:
                seen = []
                for idx in np.argsort(n_sc)[::-1]:
                    md = node_to_mod[int(idx)]
                    if md not in seen:
                        seen.append(md)
                    if len(seen) == 3:
                        break
                tm = set(seen)
            else:
                tm = set(np.argsort(m_sc)[::-1][:3].tolist())
            mpr = len(tm & true_mods) / 3.0
            return pr3, mpr, 1.0 - mpr

        sp = np.nan_to_num(np.array([abs(spearmanr(X_s[:, j], ys)[0]) for j in range(p)], dtype=float), nan=0.0)
        wr = np.abs(Ridge(alpha=500.0).fit(X_s, ys).coef_)
        wet = ExtraTreesRegressor(n_estimators=100, max_features=0.5, min_samples_leaf=2, random_state=trial, n_jobs=-1).fit(X_s, ys).feature_importances_
        Xo, yo = class_orth(X_s, ys[:, None], chem_classes)
        yo = yo.ravel()
        wdml = np.abs(Ridge(alpha=250.0).fit(Xo, yo).coef_)

        # Proposed: Deconfounded size-normalized module stability (20 halves)
        m_freq = np.zeros(len(comps))
        n_freq = np.zeros(p)
        for _ in range(10):
            perm = rng.permutation(n)
            for h in (perm[: n // 2], perm[n // 2 :]):
                Xh, yh = class_orth(X_s[h], ys[h, None], chem_classes[h])
                wg = np.abs(np.linalg.solve(Xh.T @ Xh + 200.0 * np.eye(p) + 40.0 * L_x, Xh.T @ yh.ravel()))
                n_freq[np.argsort(wg)[::-1][:5]] += 1
                me = np.array([np.max(wg[c]) for c in comps])
                m_freq[np.argsort(me)[::-1][:3]] += 1
        wg_f = np.abs(np.linalg.solve(Xo.T @ Xo + 200.0 * np.eye(p) + 40.0 * L_x, Xo.T @ yo))
        me_f = np.array([np.max(wg_f[c]) for c in comps])
        n_prop = n_freq / 20.0 + 1e-3 * (wg_f / (wg_f.max() + 1e-8))
        m_prop = m_freq / 20.0 + 1e-3 * (me_f / (me_f.max() + 1e-8))

        for mname, args in zip(methods, [(sp, None), (wr, None), (wet, None), (wdml, None), (n_prop, m_prop)]):
            pr3, mpr, mfdr = eval_rank(*args)
            rec[mname]["prec3"].append(pr3)
            rec[mname]["mod_prec3"].append(mpr)
            rec[mname]["mod_fdr3"].append(mfdr)

    return pd.DataFrame([
        {
            "method": m,
            "node_Prec@3": float(np.mean(rec[m]["prec3"])),
            "module_Prec@3": float(np.mean(rec[m]["mod_prec3"])),
            "module_FDR@3": float(np.mean(rec[m]["mod_fdr3"])),
        }
        for m in methods
    ])


def run_exp7d_counterfactual_odor(X_raw, Y_raw, feat_names, sens_21):
    """
    Sparse Manifold & Conformal-Safe Counterfactual Odor Editing (SM-CSCE):
    Edit 40 unpleasant odorants (VALENCE < 35) toward Pleasant/Fruity/Sweet odor space (VALENCE >= 55)
    under:
      - Constitutional hard safety bounds: nS <= x0[nS], nN <= x0[nN] (prevent sulfur/amine malodors)
      - Conformal-Safe L1 malodor composite proxy (mean of GARLIC, DECAYED, SWEATY, FISH) non-increase!
    """
    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(X_raw)
    yj = PowerTransformer(method="yeo-johnson", standardize=True)
    Xz = yj.fit_transform(X)

    val_col = sens_21.index("VALENCE/PLEASANTNESS")
    mal_cols = [sens_21.index(c) for c in ["GARLIC", "DECAYED", "SWEATY", "FISH"]]
    y_val = Y_raw[:, val_col]
    y_mal = Y_raw[:, mal_cols].mean(axis=1)
    y_pleas = (y_val >= 50.0).astype(int)

    # Fit evaluators: Pleasantness gate (Logistic + ExtraTrees) + L1 Malodor proxy (XGB-L1)
    m_val_lin = Ridge(alpha=200.0).fit(Xz, y_val)
    m_val_et = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1).fit(X, y_val)
    m_pl_lr = LogisticRegression(C=0.3, max_iter=1000).fit(Xz, y_pleas)
    m_pl_et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=-1).fit(X, y_pleas)
    m_mal = XGBRegressor(
        objective="reg:absoluteerror", n_estimators=120, max_depth=3, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, reg_alpha=1.0,
        random_state=42, verbosity=0, n_jobs=1
    ).fit(X, y_mal)

    def eval_odor(X_in):
        Z_in = yj.transform(X_in)
        v_hat = 0.40 * m_val_lin.predict(Z_in) + 0.60 * m_val_et.predict(X_in)
        p_pl = 0.50 * m_pl_lr.predict_proba(Z_in)[:, 1] + 0.50 * m_pl_et.predict_proba(X_in)[:, 1]
        mal_hat = m_mal.predict(X_in)
        return v_hat, p_pl, mal_hat

    # 40 unpleasant source molecules (VALENCE < 35)
    unp_idx = np.where(y_val < 35.0)[0]
    rng = np.random.default_rng(42)
    src_idx = rng.choice(unp_idx, size=min(40, len(unp_idx)), replace=False)

    # Target pleasant molecules (VALENCE >= 55)
    pl_mask = (y_val >= 55.0)
    X_pl, Z_pl = X[pl_mask], Xz[pl_mask]
    mu_z_pl = Z_pl.mean(axis=0)
    med_x_pl = np.median(X_pl, axis=0)
    prec_pl = LedoitWolf().fit(Z_pl).precision_
    p02, p98 = np.quantile(X, 0.02, axis=0), np.quantile(X, 0.98, axis=0)

    # Copula pool of pleasant molecules
    n_pl, p = X_pl.shape
    U = np.column_stack([pd.Series(X_pl[:, j]).rank(method="average").values / (n_pl + 1.0) for j in range(p)])
    Zr = norm.ppf(np.clip(U, 1e-4, 1 - 1e-4))
    cov = LedoitWolf().fit(Zr).covariance_
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-8))
    corr = 0.80 * (cov / np.outer(sd, sd)) + 0.20 * np.eye(p)
    L_c = np.linalg.cholesky(corr + 1e-6 * np.eye(p))
    Ug = norm.cdf(rng.standard_normal((400, p)) @ L_c.T)
    cop_pool = np.column_stack([np.quantile(X_pl[:, j], Ug[:, j]) for j in range(p)])

    # Hard constitutional bounds (nS, nN non-increase)
    def_idx = [feat_names.index(c) for c in ["nS", "nN"] if c in feat_names]
    v0_all, _, mal0_all = eval_odor(X[src_idx])

    def summarize(name, X_cf):
        v1, p1, mal1 = eval_odor(X_cf)
        Z_cf = yj.transform(X_cf)
        l0s, l2s, viols, mahals = [], [], [], []
        for i, s_i in enumerate(src_idx):
            x0, x1 = X[s_i], X_cf[i]
            l0s.append(int(np.sum(np.abs(x1 - x0) > 1e-5)))
            l2s.append(float(np.linalg.norm(Z_cf[i] - Xz[s_i])))
            viols.append(sum(1 for d_i in def_idx if x1[d_i] > x0[d_i] + 1e-5))
            dz = Z_cf[i] - mu_z_pl
            mahals.append(float(np.sqrt(max(0.0, dz @ prec_pl @ dz)) / np.sqrt(p)))
        return {
            "method": name,
            "mean_L0_edited": float(np.mean(l0s)),
            "mean_pred_valence": float(np.mean(v1)),
            "mean_delta_valence": float(np.mean(v1 - v0_all)),
            "pleasant_gate_rate": float(np.mean(p1 >= 0.50)),
            "mean_P_pleasant": float(np.mean(p1)),
            "constit_violations": int(np.sum(viols)),
            "malodor_noninc_rate": float(np.mean(mal1 <= mal0_all + 1e-3)),
            "mean_delta_malodor": float(np.mean(mal1 - mal0_all)),
            "mean_norm_mahal": float(np.mean(mahals)),
            "mean_edit_L2_yj": float(np.mean(l2s)),
        }

    rows = [summarize("0. Unedited Unpleasant Source (VAL<35)", X[src_idx].copy())]

    # Baseline 1: Dense Gaussian Copula (k=250)
    X_cop = []
    for i, s_i in enumerate(src_idx):
        x0 = X[s_i]
        pool = cop_pool.copy()
        for d_i in def_idx:
            pool[:, d_i] = np.minimum(pool[:, d_i], x0[d_i])
        vp, pp, mp = eval_odor(pool)
        dz = np.linalg.norm(yj.transform(pool) - Xz[s_i], axis=1)
        sc = pp + 0.02 * vp - 0.15 * np.maximum(0.0, mp - mal0_all[i]) - 0.02 * dz
        X_cop.append(pool[int(np.argmax(sc))])
    rows.append(summarize("1. Baseline: Dense Gaussian Copula (k=250)", np.vstack(X_cop)))

    # Baseline 2: Dense Prototype Shift (k=250)
    X_proto = []
    for i, s_i in enumerate(src_idx):
        x0 = X[s_i]
        best_x, best_sc = x0.copy(), -1e9
        for lam in np.linspace(0.2, 1.0, 17):
            cand = (1.0 - lam) * x0 + lam * med_x_pl
            for d_i in def_idx:
                cand[d_i] = min(cand[d_i], x0[d_i])
            vc, pc, mc = eval_odor(cand[None, :])
            sc = float(pc[0] + 0.02 * vc[0] - 0.15 * max(0.0, mc[0] - mal0_all[i]) - 0.10 * lam)
            if sc > best_sc:
                best_sc = sc; best_x = cand
        X_proto.append(best_x)
    rows.append(summarize("2. Baseline: Dense Prototype Shift (k=250)", np.vstack(X_proto)))

    # Proposed SM-CSCE across sparsity budgets k in {5, 10, 20, 40, 250}
    w_v = m_val_lin.coef_ / (np.linalg.norm(m_val_lin.coef_) + 1e-8)
    w_p = m_pl_lr.coef_[0] / (np.linalg.norm(m_pl_lr.coef_[0]) + 1e-8)
    w_comb = 0.5 * w_v + 0.5 * w_p
    mal_imp_idx = set(np.where(m_mal.feature_importances_ > 0)[0].tolist())

    for k_b in [5, 10, 20, 40, 250]:
        X_sm = []
        for i, s_i in enumerate(src_idx):
            x0, z0 = X[s_i], Xz[s_i]
            dir_v = mu_z_pl - z0
            lev = np.abs(w_comb * dir_v) + 0.25 * np.abs(dir_v)
            edit_idx = np.arange(p) if k_b >= p else np.argsort(lev)[::-1][:k_b]

            lb_r = np.minimum(x0[edit_idx], p02[edit_idx])
            ub_r = np.maximum(x0[edit_idx], p98[edit_idx])
            for loc_j, g_j in enumerate(edit_idx):
                if g_j in def_idx:
                    ub_r[loc_j] = min(ub_r[loc_j], x0[g_j])
            x_lo = x0.copy(); x_lo[edit_idx] = lb_r
            x_hi = x0.copy(); x_hi[edit_idx] = ub_r
            z_lo = yj.transform(x_lo[None, :])[0, edit_idx]
            z_hi = yj.transform(x_hi[None, :])[0, edit_idx]
            b_lo, b_hi = np.minimum(z_lo, z_hi), np.maximum(z_lo, z_hi)
            bounds = list(zip(b_lo, b_hi))
            z_init = np.clip(z0[edit_idx] + 0.65 * (mu_z_pl[edit_idx] - z0[edit_idx]), b_lo, b_hi)

            def obj(z_sub):
                zf = z0.copy(); zf[edit_idx] = z_sub
                vl = float(m_val_lin.predict(zf[None, :])[0])
                pl = float(m_pl_lr.predict_proba(zf[None, :])[0, 1])
                dz = zf - mu_z_pl
                man = 0.005 * float(dz @ prec_pl @ dz) / p
                prox = 0.03 * float(np.mean((z_sub - mu_z_pl[edit_idx]) ** 2)) + 0.02 * float(np.mean((z_sub - z0[edit_idx]) ** 2))
                return -0.04 * vl - 1.2 * np.log(max(pl, 1e-5)) + man + prox

            res = minimize(obj, z_init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 50})
            z_opt = z0.copy(); z_opt[edit_idx] = res.x
            x_opt = yj.inverse_transform(z_opt[None, :])[0]
            x_cand = x0.copy(); x_cand[edit_idx] = x_opt[edit_idx]
            for d_i in def_idx:
                x_cand[d_i] = min(x_cand[d_i], x0[d_i])

            # Selective coordinate-wise malodor guard (exact same mechanism as Beer Exp 5!)
            m0 = mal0_all[i]
            m1 = float(m_mal.predict(x_cand[None, :])[0])
            if m1 > m0 + 1e-3:
                ed_mal = [g for g in edit_idx if g in mal_imp_idx]
                if ed_mal:
                    imps = []
                    for g in ed_mal:
                        xr = x_cand.copy(); xr[g] = x0[g]
                        imps.append((m1 - float(m_mal.predict(xr[None, :])[0]), g))
                    imps.sort(reverse=True)
                    xw, mw = x_cand.copy(), m1
                    for red, g in imps:
                        if mw <= m0 + 1e-3:
                            break
                        if red <= 0:
                            continue
                        for a_g in [0.5, 0.25, 0.0]:
                            xt = xw.copy(); xt[g] = x0[g] + a_g * (x_cand[g] - x0[g])
                            mt = float(m_mal.predict(xt[None, :])[0])
                            if mt < mw:
                                xw, mw = xt, mt
                            if mw <= m0 + 1e-3:
                                break
                    x_cand = xw
            X_sm.append(x_cand)
        rows.append(summarize(f"3. Proposed SM-CSCE (k={k_b})", np.vstack(X_sm)))

    return pd.DataFrame(rows)


def main():
    X_raw, Y_raw, Y_std, chem_classes, feat_names, sens_21, L_x, comps, node_to_mod = load_dream_data(target_p=250)
    print(f"Loaded DREAM Olfaction: n={len(X_raw)}, p={len(feat_names)}, q={len(sens_21)}, modules={len(comps)}")
    print("Chemical classes:", pd.Series(chem_classes).value_counts().to_dict())

    df7a_detail, df7a_agg = run_exp7a_skewed_malodor(X_raw, Y_std, sens_21)
    print("\n=== Experiment 7A: Skewed Malodor Proxy (GARLIC/DECAYED/SWEATY/FISH, 5x5 CV) ===")
    print(df7a_agg.to_string(index=False))

    df7b_pred, df7b_ord, loco_res = run_exp7b_multioutput_ordinal_conformal(X_raw, Y_std, chem_classes, L_x)
    print("\n=== Experiment 7B-1: 21-Sensory Multi-Output Prediction & Conformal 90% UQ (5x5 CV) ===")
    print(df7b_pred.to_string(index=False))
    print("Leave-One-Chemical-Class-Out (LOCO):", loco_res)
    print("\n=== Experiment 7B-2: Severe-Imbalance 7-Grade Ordinal Tail Calibration ===")
    print(df7b_ord.to_string(index=False))

    df7c_oracle = run_exp7c_oracle_and_deconfounding(X_raw, Y_std, chem_classes, L_x, comps, node_to_mod)
    print("\n=== Experiment 7C: DREAM Semi-Synthetic Oracle (30 Trials, Real 250-Dim Dragon Cov + 6 Classes) ===")
    print(df7c_oracle.to_string(index=False))

    df7d_cf = run_exp7d_counterfactual_odor(X_raw, Y_raw, feat_names, sens_21)
    print("\n=== Experiment 7D: Sparse Conformal-Safe Counterfactual Odor Editing (40 Unpleasant -> Pleasant) ===")
    print(df7d_cf.to_string(index=False))

    df7a_agg.to_csv(os.path.join(RES_DIR, "exp7_dream_malodor_proxy.csv"), index=False)
    df7b_pred.to_csv(os.path.join(RES_DIR, "exp7_dream_prediction.csv"), index=False)
    df7b_ord.to_csv(os.path.join(RES_DIR, "exp7_dream_ordinal.csv"), index=False)
    df7c_oracle.to_csv(os.path.join(RES_DIR, "exp7_dream_oracle.csv"), index=False)
    df7d_cf.to_csv(os.path.join(RES_DIR, "exp7_dream_counterfactual.csv"), index=False)
    with open(os.path.join(RES_DIR, "exp7_dream_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "malodor_proxy_agg": df7a_agg.to_dict(orient="records"),
            "malodor_proxy_detail": df7a_detail.to_dict(orient="records"),
            "prediction": df7b_pred.to_dict(orient="records"),
            "loco": loco_res,
            "ordinal": df7b_ord.to_dict(orient="records"),
            "oracle": df7c_oracle.to_dict(orient="records"),
            "counterfactual": df7d_cf.to_dict(orient="records"),
        }, f, indent=2)


if __name__ == "__main__":
    main()
