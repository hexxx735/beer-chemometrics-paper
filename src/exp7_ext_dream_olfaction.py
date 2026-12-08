"""
Experiment 7: External Benchmark 2 — DREAM Olfaction (n=338, p=206, q=21, 6 Chemical Classes)
=============================================================================================
Zero-leakage validation across all three modules:
7A. Skewed malodor proxies (GARLIC, DECAYED, SWEATY, FISH) with exact one-sided Split-Conformal
    upper bounds (5x5 repeated CV).
7B. 21-target multi-output prediction, graph ablations (in-fold L_X and L_Y rebuilt strictly on
    training rows), Nested Adaptive Stacking on the EXACT SAME 5x5 outer splits, exact
    Split-Conformal per-target marginal AND simultaneous 21-target joint coverage, inner-OOF
    7-grade ordinal calibration, and Leave-One-Class-Out (LOCO) with in-fold graphs.
7C. Semi-synthetic ground-truth oracle (30 trials on real 206-dim covariance + 6 classes,
    feature-only Spearman graph) comparing Plain Ridge, Group-Adjusted Ridge, and Size-Norm Module.
7D. Held-out-source 5-fold sparse counterfactual odor editing (40 unpleasant molecules, VAL < 35):
    - Strictly excludes held-out sources from BOTH optimizer surrogate models AND a distinct
      independent frozen evaluator (RandomForest valence, ExtraTrees pleasant gate, RandomForest
      L1 malodor proxy).
    - Benchmarks dense baselines, same-k Sparse Prototype baseline, and guard ablations
      (No Guard / Uniform Guard / Proposed SMCE Algorithm 1 Selective Guard + Explicit Full Reset).
    - Explicitly separates: optimizer gate (P_opt >= 0.5), independent gate (P_ind >= 0.5),
      independent continuous valence attainment (Valence >= 55 AND Valence >= 50), guard &
      independent malodor proxy non-worsening, hard constitutional violations (nS, nN),
      and joint success rates.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from scipy.linalg import eigh
from scipy.stats import spearmanr, norm
from scipy.optimize import minimize
from sklearn.model_selection import RepeatedKFold, LeaveOneGroupOut, KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.covariance import LedoitWolf
from sklearn.metrics import mean_absolute_error, recall_score
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakfree_protocol import (
    spearman_matrix, infold_laplacians, outer_fold_bank, combine_banks,
    conformal_metrics, upper_conformal_metrics, simplex_weights,
)

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DREAM_DIR = os.path.join(PROJECT_DIR, "data", "external", "dream_olfaction")
RES_DIR = os.path.join(PROJECT_DIR, "results")
CUM_PROBS = [0.3977, 0.6602, 0.8338, 0.9484, 0.9912, 0.9992]


def load_dream_data(target_p=250):
    desc = pd.read_csv(os.path.join(DREAM_DIR, "molecular_descriptors_data.txt"), sep="\t")
    tr = pd.read_csv(os.path.join(DREAM_DIR, "TrainSet.txt"), sep="\t")

    sens_21 = list(tr.columns[6:])
    tr_hi = tr[tr["Intensity"].astype(str).str.strip().str.lower() == "high"]
    mol_sens = tr_hi.groupby("Compound Identifier")[sens_21].mean()

    common_cids = sorted(set(mol_sens.index) & set(desc["CID"]))
    desc_sub = desc.set_index("CID").loc[common_cids].copy()
    Y_raw = mol_sens.loc[common_cids, sens_21].values.astype(float)
    Y_std = (Y_raw - Y_raw.mean(axis=0)) / np.maximum(Y_raw.std(axis=0), 1e-8)

    def assign_chem_class(row):
        if row.get("nS", 0) > 0: return "Sulfur"
        if row.get("nN", 0) > 0: return "Nitrogen"
        if row.get("nRCOOR", 0) > 0: return "Ester"
        if row.get("nO", 0) > 0 and row.get("nBM", 0) >= 6: return "Aromatic_O"
        if row.get("nO", 0) > 0: return "Aliphatic_O"
        return "Hydrocarbon_Other"

    chem_classes = np.array([assign_chem_class(desc_sub.iloc[i]) for i in range(len(desc_sub))])

    # Strictly unsupervised descriptor deduplication (uses ONLY Dragon features, zero labels)
    core_cols = [c for c in ["MW", "ALOGP", "nS", "nN", "nO", "nC", "nBM", "nRCOOR",
                             "complexity from pubmed", "AMW", "Sv", "Se", "Sp", "Si"] if c in desc_sub.columns]
    cands = []
    for c in desc_sub.columns:
        if c in core_cols:
            continue
        col = pd.to_numeric(desc_sub[c], errors="coerce")
        if col.isna().mean() < 0.05 and col.nunique(dropna=True) > 10:
            cands.append(c)
    df_c = desc_sub[core_cols + cands].apply(pd.to_numeric, errors="coerce")
    uniq_counts = [df_c[c].nunique() for c in cands]
    pool_names = core_cols + [cands[i] for i in np.argsort(uniq_counts)[::-1][:650]]
    imp = SimpleImputer(strategy="median")
    M_pool = StandardScaler().fit_transform(
        np.arcsinh(imp.fit_transform(desc_sub[pool_names].apply(pd.to_numeric, errors="coerce").values))
    )
    R_pool = np.abs(np.corrcoef(M_pool, rowvar=False))
    selected_local = list(range(len(core_cols)))
    for idx in range(len(core_cols), len(pool_names)):
        if len(selected_local) >= target_p:
            break
        if np.max(R_pool[idx, selected_local]) < 0.92:
            selected_local.append(idx)
    feat_names = [pool_names[i] for i in selected_local]
    X_raw = desc_sub[feat_names].apply(pd.to_numeric, errors="coerce").values.astype(float)

    # Feature-only graph for unsupervised oracle module definition (Exp 7C only)
    R_x = spearman_matrix(X_raw)
    np.fill_diagonal(R_x, 0.0)
    A_x = np.where(R_x >= 0.5, R_x, 0.0)
    d_x = A_x.sum(axis=1)
    inv_dx = np.where(d_x > 0, 1.0 / np.sqrt(np.maximum(d_x, 1e-12)), 0.0)
    L_x_unsup = np.eye(len(feat_names)) - (inv_dx[:, None] * A_x * inv_dx[None, :])
    L_x_unsup[d_x == 0, d_x == 0] = 0.0

    G = nx.Graph(); G.add_nodes_from(range(len(feat_names)))
    for i in range(len(feat_names)):
        for j in range(i + 1, len(feat_names)):
            if abs(R_x[i, j]) >= 0.70:
                G.add_edge(i, j)
    comps = [sorted(list(c)) for c in nx.connected_components(G)]
    node_to_mod = {nd: mid for mid, comp in enumerate(comps) for nd in comp}
    return X_raw, Y_raw, Y_std, chem_classes, feat_names, sens_21, L_x_unsup, comps, node_to_mod


class DualGraphMultiTask:
    def __init__(self, lam0=300.0, lamX=0.0, lamY=0.0, L_x=None, L_y=None):
        self.lam0, self.lamX, self.lamY, self.L_x, self.L_y = lam0, lamX, lamY, L_x, L_y

    def fit(self, X, Y):
        self.ym_ = Y.mean(axis=0, keepdims=True)
        Yc = Y - self.ym_
        A = X.T @ X + self.lam0 * np.eye(X.shape[1])
        if self.lamX > 0 and self.L_x is not None:
            A = A + self.lamX * self.L_x
        if self.lamY > 0 and self.L_y is not None:
            ea, Ua = eigh(A)
            eb, Ub = eigh(self.lamY * self.L_y)
            Wt = (Ua.T @ (X.T @ Yc) @ Ub) / np.maximum(ea[:, None] + eb[None, :], 1e-12)
            self.W_ = Ua @ Wt @ Ub.T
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
    """Exact one-sided split-conformal upper bounds on the 4 skewed malodor targets (5x5 CV)."""
    malodors = ["GARLIC", "DECAYED", "SWEATY", "FISH"]
    splits = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(X_raw))
    rows = []

    for mname in malodors:
        y = Y_std[:, sens_21.index(mname)]

        def eval_one(label, fn):
            P_rep = np.zeros((5, len(y)))
            cov90s, mar90s = [], []
            for idx, (tr, te) in enumerate(splits):
                bank = outer_fold_bank(fn, tr, te, cal_frac=0.20, seed=idx, need_inner=False)
                P_rep[idx // 5, te] = bank["P_te"].ravel()
                c = upper_conformal_metrics(y, te, bank, alpha=0.10)
                cov90s.append(c["cov_upper"]); mar90s.append(c["margin_upper"])
            maes = [mean_absolute_error(y, P_rep[r]) for r in range(5)]
            sps = [0.0 if np.isnan(spearmanr(y, P_rep[r])[0]) else spearmanr(y, P_rep[r])[0] for r in range(5)]
            rows.append({
                "target": mname, "model": label,
                "mae": float(np.mean(maes)), "spearman": float(np.mean(sps)),
                "split_cov90_upper": float(np.mean(cov90s)), "split_margin90_upper": float(np.mean(mar90s)),
            })

        eval_one("Baseline: Training Median", lambda tr, ev: np.full(len(ev), np.median(y[tr])))
        eval_one("L2 Ridge (p=206)", lambda tr, ev: Ridge(alpha=500.0).fit(make_prep().fit_transform(X_raw[tr]), y[tr]).predict(make_prep().fit(X_raw[tr]).transform(X_raw[ev])))
        eval_one("L2 Random Forest (p=206)", lambda tr, ev: RandomForestRegressor(n_estimators=120, min_samples_leaf=3, max_features=0.5, random_state=42, n_jobs=-1).fit(SimpleImputer(strategy="median").fit_transform(X_raw[tr]), y[tr]).predict(SimpleImputer(strategy="median").fit(X_raw[tr]).transform(X_raw[ev])))
        eval_one("XGB-L1 (MAE-aligned, p=206)", lambda tr, ev: XGBRegressor(objective="reg:absoluteerror", n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, reg_alpha=1.0, random_state=42, verbosity=0, n_jobs=1).fit(SimpleImputer(strategy="median").fit_transform(X_raw[tr]), y[tr]).predict(SimpleImputer(strategy="median").fit(X_raw[tr]).transform(X_raw[ev])))

    df = pd.DataFrame(rows)
    agg = df.groupby("model", as_index=False)[["mae", "spearman", "split_cov90_upper", "split_margin90_upper"]].mean().sort_values("mae")
    return df, agg


def run_exp7b_multioutput_ordinal_conformal(X_raw, Y_std, chem_classes):
    """Unified 5x5 CV: in-fold L_X & L_Y, Nested Stacking, Split Conformal (marginal + 21-target joint), inner-OOF ordinal, in-fold LOCO."""
    n, q = Y_std.shape
    splits = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(X_raw))
    n_rep = 5
    lap_cache = {}

    def laps(idx):
        key = hash(np.asarray(idx).tobytes())
        if key not in lap_cache:
            Xi = SimpleImputer(strategy="median").fit_transform(X_raw[idx])
            lap_cache[key] = infold_laplacians(np.arcsinh(Xi), Y_std[idx], thr_x=0.5, thr_y=0.35)
        return lap_cache[key]

    def dg_fn(l0, lx, ly):
        def f(tr, ev):
            prep = make_prep()
            Xtr, Xev = prep.fit_transform(X_raw[tr]), prep.transform(X_raw[ev])
            Lx, Ly = laps(tr) if (lx > 0 or ly > 0) else (None, None)
            return DualGraphMultiTask(l0, lx, ly, Lx, Ly).fit(Xtr, Y_std[tr]).predict(Xev)
        return f

    def pls_fn(tr, ev):
        prep = make_prep()
        return PLSRegression(n_components=10).fit(prep.fit_transform(X_raw[tr]), Y_std[tr]).predict(prep.transform(X_raw[ev]))

    def rf_fn(tr, ev):
        imp = SimpleImputer(strategy="median")
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1).fit(imp.fit_transform(X_raw[tr]), Y_std[tr]).predict(imp.transform(X_raw[ev]))

    def et_fn(tr, ev):
        imp = SimpleImputer(strategy="median")
        return ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, max_features=0.5, random_state=42, n_jobs=-1).fit(imp.fit_transform(X_raw[tr]), Y_std[tr]).predict(imp.transform(X_raw[ev]))

    base_specs = [
        ("Training Median", lambda tr, ev: np.tile(np.median(Y_std[tr], axis=0), (len(ev), 1)), False),
        ("PLS-R (10 comps)", pls_fn, False),
        ("Plain Ridge (lam0=500)", dg_fn(500.0, 0.0, 0.0), False),
        ("Ablation: Feature Graph G_X only", dg_fn(300.0, 200.0, 0.0), False),
        ("Ablation: Target Graph G_Y only", dg_fn(400.0, 0.0, 80.0), False),
        ("Dual-Graph Linear (G_X + G_Y)", dg_fn(300.0, 200.0, 80.0), True),
        ("Multi-Output RF (150)", rf_fn, True),
        ("ExtraTrees Multi-Output (250)", et_fn, True),
    ]
    DG, RF, ET = "Dual-Graph Linear (G_X + G_Y)", "Multi-Output RF (150)", "ExtraTrees Multi-Output (250)"

    banks = {name: [] for name, _, _ in base_specs}
    for fi, (tr, te) in enumerate(splits):
        for name, fn, need_in in base_specs:
            banks[name].append(outer_fold_bank(fn, tr, te, cal_frac=0.20, n_inner=4, seed=fi, need_inner=need_in))
        print(f"  Exp 7B fold {fi + 1}/25 done", flush=True)

    banks["Fixed Blend (0.35 DG + 0.45 ET + 0.20 RF)"] = [
        combine_banks([banks[DG][i], banks[ET][i], banks[RF][i]], [0.35, 0.45, 0.20]) for i in range(25)
    ]
    stack_w, stack_banks = [], []
    for i in range(25):
        bd, be, br = banks[DG][i], banks[ET][i], banks[RF][i]
        w = simplex_weights([bd["P_in"], be["P_in"], br["P_in"]], Y_std[bd["prop"]])
        stack_w.append(w)
        stack_banks.append(combine_banks([bd, be, br], list(w)))
    banks["Nested Adaptive Stacking (DG, ET, RF)"] = stack_banks

    rows = []
    for name, blist in banks.items():
        P_full = np.zeros((n_rep, n, q))
        cm, wm, cj, wj = [], [], [], []
        for i, (tr, te) in enumerate(splits):
            b = blist[i]
            P_full[i // 5, te] = b["P_te"]
            c = conformal_metrics(Y_std, te, b, alpha=0.10)
            cm.append(c["cov_marginal"]); wm.append(c["width_marginal"])
            cj.append(c["cov_joint"]); wj.append(c["width_joint"])
        maes = [np.mean(np.abs(Y_std - P_full[r])) for r in range(n_rep)]
        rmses = [np.mean(np.sqrt(np.mean((Y_std - P_full[r]) ** 2, axis=0))) for r in range(n_rep)]
        sps = [np.mean([0.0 if np.isnan(spearmanr(Y_std[:, j], P_full[r][:, j])[0]) else spearmanr(Y_std[:, j], P_full[r][:, j])[0] for j in range(q)]) for r in range(n_rep)]
        rows.append({
            "model": name,
            "macro_mae": float(np.mean(maes)), "macro_mae_std": float(np.std(maes)),
            "macro_rmse": float(np.mean(rmses)), "macro_spearman": float(np.mean(sps)),
            "split_conf90_cov_marginal": float(np.mean(cm)), "split_conf90_width_marginal": float(np.mean(wm)),
            "split_conf90_cov_joint": float(np.mean(cj)), "split_conf90_width_joint": float(np.mean(wj)),
        })
    W = np.array(stack_w)
    w_mean = {"DG": float(W[:, 0].mean()), "ET": float(W[:, 1].mean()), "RF": float(W[:, 2].mean())}

    # Leak-free inner-OOF 7-grade ordinal calibration
    ord_rows = []
    for bname, mkey in [("ExtraTrees", ET), ("Nested Adaptive Stacking", "Nested Adaptive Stacking (DG, ET, RF)")]:
        blist = banks[mkey]
        for mode in ["naive_direct", "quantile_calibrated"]:
            gt_all, gp_all = [[] for _ in range(n_rep)], [[] for _ in range(n_rep)]
            for i, (tr, te) in enumerate(splits):
                b = blist[i]
                cuts_true = np.quantile(Y_std[tr].ravel(), CUM_PROBS)
                g_true = np.digitize(Y_std[te], cuts_true)
                P = b["P_te"]
                g_pred = np.digitize(P, cuts_true) if mode == "naive_direct" else np.digitize(P, np.quantile(b["P_in"].ravel(), CUM_PROBS))
                gt_all[i // 5].append(g_true.ravel()); gp_all[i // 5].append(g_pred.ravel())
            ex, w1, mr, r4, r56 = [], [], [], [], []
            for r in range(n_rep):
                gt, gp = np.concatenate(gt_all[r]), np.concatenate(gp_all[r])
                ex.append(np.mean(gp == gt))
                w1.append(np.mean(np.abs(gp - gt) <= 1))
                recs = recall_score(gt, gp, labels=list(range(7)), average=None, zero_division=0)
                mr.append(np.mean(recs)); r4.append(recs[4])
                r56.append(np.mean(gp[gt >= 5] >= 5) if (gt >= 5).any() else 0.0)
            ord_rows.append({
                "backbone": bname, "calibration": mode,
                "exact_hit": float(np.mean(ex)), "within1_hit": float(np.mean(w1)),
                "macro_recall_7": float(np.mean(mr)), "recall_g4": float(np.mean(r4)),
                "recall_g5_or_6": float(np.mean(r56)),
            })

    # LOCO (Leave-One-Chemical-Class-Out) with strictly in-fold L_X & L_Y
    logo = LeaveOneGroupOut()
    lp_med, lp_ridge, lp_dg, lp_hyb = [np.zeros_like(Y_std) for _ in range(4)]
    for tr, te in logo.split(X_raw, Y_std, groups=chem_classes):
        lp_med[te] = np.median(Y_std[tr], axis=0)
        lp_ridge[te] = dg_fn(500.0, 0.0, 0.0)(tr, te)
        lp_dg[te] = dg_fn(300.0, 200.0, 80.0)(tr, te)
        lp_hyb[te] = 0.35 * lp_dg[te] + 0.45 * et_fn(tr, te) + 0.20 * rf_fn(tr, te)
    loco_res = {
        "LOCO_Median_MAE": float(np.mean(np.abs(Y_std - lp_med))),
        "LOCO_PlainRidge_MAE": float(np.mean(np.abs(Y_std - lp_ridge))),
        "LOCO_DualGraph_MAE": float(np.mean(np.abs(Y_std - lp_dg))),
        "LOCO_FixedBlend_MAE": float(np.mean(np.abs(Y_std - lp_hyb))),
    }
    return pd.DataFrame(rows).sort_values("macro_mae").reset_index(drop=True), pd.DataFrame(ord_rows), loco_res, w_mean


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
        "1. Marginal Spearman", "2. Plain Ridge (Baseline)", "3. ExtraTrees Imp.",
        "4. Group-Adjusted Ridge (DML)", "5. Proposed: Group-Adjusted + Size-Norm Module",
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
        c_map = {c: rng.normal(0.0, 1.5) for c in uniq_cls}
        c_eff = np.array([c_map[c] for c in chem_classes])
        ys = sig + 1.2 * c_eff + rng.normal(0.0, 0.65, size=n)

        def eval_rank(n_sc, m_sc=None):
            t3 = set(np.argsort(n_sc)[::-1][:3].tolist())
            pr3 = len(t3 & true_set) / 3.0
            if m_sc is None:
                seen = []
                for idx in np.argsort(n_sc)[::-1]:
                    md = node_to_mod[int(idx)]
                    if md not in seen: seen.append(md)
                    if len(seen) == 3: break
                tm = set(seen)
            else:
                tm = set(np.argsort(m_sc)[::-1][:3].tolist())
            mpr = len(tm & true_mods) / 3.0
            return pr3, mpr, 1.0 - mpr

        sp = np.nan_to_num(np.array([abs(spearmanr(X_s[:, j], ys)[0]) for j in range(p)], dtype=float), nan=0.0)
        wr = np.abs(Ridge(alpha=500.0).fit(X_s, ys).coef_)
        wet = ExtraTreesRegressor(n_estimators=100, max_features=0.5, min_samples_leaf=2, random_state=trial, n_jobs=-1).fit(X_s, ys).feature_importances_
        Xo, yo = class_orth(X_s, ys[:, None], chem_classes); yo = yo.ravel()
        wdml = np.abs(Ridge(alpha=250.0).fit(Xo, yo).coef_)

        m_freq, n_freq = np.zeros(len(comps)), np.zeros(p)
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
            rec[mname]["prec3"].append(pr3); rec[mname]["mod_prec3"].append(mpr); rec[mname]["mod_fdr3"].append(mfdr)

    return pd.DataFrame([
        {"method": m, "node_Prec@3": float(np.mean(rec[m]["prec3"])),
         "module_Prec@3": float(np.mean(rec[m]["mod_prec3"])),
         "module_FDR@3": float(np.mean(rec[m]["mod_fdr3"]))}
        for m in methods
    ])


def apply_dream_guard(x_cand, x0, edit_idx, mal_imp_set, guard_fn, mode):
    if mode == "none":
        return x_cand
    tau = float(guard_fn(x0[None, :])[0])
    m1 = float(guard_fn(x_cand[None, :])[0])
    if m1 <= tau + 1e-3:
        return x_cand
    ed_mal = [g for g in edit_idx if g in mal_imp_set]
    if not ed_mal:
        return x_cand
    if mode == "uniform":
        xw = x_cand.copy()
        for a_h in [0.5, 0.25, 0.0]:
            xt = x_cand.copy()
            xt[ed_mal] = x0[ed_mal] + a_h * (x_cand[ed_mal] - x0[ed_mal])
            xw = xt
            if float(guard_fn(xt[None, :])[0]) <= tau + 1e-3:
                break
        return xw
    # Algorithm 1: selective coordinate-wise + explicit full reset
    imps = []
    for g in ed_mal:
        xr = x_cand.copy(); xr[g] = x0[g]
        imps.append((m1 - float(guard_fn(xr[None, :])[0]), g))
    imps.sort(reverse=True)
    xw, mw = x_cand.copy(), m1
    for red, g in imps:
        if mw <= tau + 1e-3: break
        if red <= 0: continue
        for a_g in [0.5, 0.25, 0.0]:
            xt = xw.copy(); xt[g] = x0[g] + a_g * (x_cand[g] - x0[g])
            mt = float(guard_fn(xt[None, :])[0])
            if mt < mw:
                xw, mw = xt, mt
            if mw <= tau + 1e-3: break
    if mw > tau + 1e-3:
        xw[ed_mal] = x0[ed_mal]
    return xw


def run_exp7d_counterfactual_odor(X_raw, Y_raw, feat_names, sens_21):
    """
    Held-out-source 5-fold counterfactual odor editing (40 unpleasant molecules VAL < 35)
    with independent frozen evaluator (RF valence, ET pleasant classifier, RF-L1 malodor)
    and same-k Sparse Prototype + No-Guard / Uniform / Selective-Reset (Alg. 1) ablations.
    """
    val_col = sens_21.index("VALENCE/PLEASANTNESS")
    mal_cols = [sens_21.index(c) for c in ["GARLIC", "DECAYED", "SWEATY", "FISH"]]
    y_val = Y_raw[:, val_col]
    y_mal = Y_raw[:, mal_cols].mean(axis=1)
    y_pleas = (y_val >= 50.0).astype(int)
    p = len(feat_names)
    def_idx = [feat_names.index(c) for c in ["nS", "nN"] if c in feat_names]

    rng = np.random.default_rng(42)
    unp_idx = np.where(y_val < 35.0)[0]
    src_idx = rng.choice(unp_idx, size=min(40, len(unp_idx)), replace=False)

    method_keys = [
        "0. Unedited Unpleasant Source (VAL<35)",
        "1. Dense Gaussian Copula (k=206)",
        "2. Dense Prototype Shift (k=206)",
    ]
    for k_b in [10, 20, 40, 80]:
        method_keys.append(f"3. Sparse Prototype (k={k_b})")
        method_keys.append(f"4. SMCE No Guard (k={k_b})")
        method_keys.append(f"5. SMCE Uniform Guard (k={k_b})")
        method_keys.append(f"6. Proposed SMCE Alg. 1 (k={k_b})")

    records = {mk: [] for mk in method_keys}
    kf_src = KFold(n_splits=5, shuffle=True, random_state=42)

    for fold_i, (_, te_pos) in enumerate(kf_src.split(src_idx)):
        held_out = src_idx[te_pos]
        tr_mask = np.ones(len(y_val), dtype=bool)
        tr_mask[held_out] = False

        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X_raw[tr_mask])
        # Use invertible asinh + StandardScaler (stable on extreme held-out Dragon descriptors!)
        sc_as = StandardScaler()
        Ztr = sc_as.fit_transform(np.arcsinh(Xtr))

        def to_z(X_in):
            return sc_as.transform(np.arcsinh(X_in))

        def from_z(Z_in):
            return np.sinh(sc_as.inverse_transform(Z_in))
        yv_tr, ym_tr, yp_tr = y_val[tr_mask], y_mal[tr_mask], y_pleas[tr_mask]

        # Optimizer surrogates (strictly excluding held_out)
        m_val_lin = Ridge(alpha=200.0).fit(Ztr, yv_tr)
        m_pl_lr = LogisticRegression(C=0.3, max_iter=1000).fit(Ztr, yp_tr)
        m_mal_guard = XGBRegressor(
            objective="reg:absoluteerror", n_estimators=120, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, reg_alpha=1.0,
            random_state=42 + fold_i, verbosity=0, n_jobs=1
        ).fit(Xtr, ym_tr)

        # Independent frozen evaluator (distinct tree model families; NEVER seen by optimizer!)
        m_val_ind = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5, random_state=100 + fold_i, n_jobs=-1).fit(Xtr, yv_tr)
        m_pl_ind = ExtraTreesClassifier(n_estimators=250, min_samples_leaf=2, max_features="sqrt", random_state=100 + fold_i, n_jobs=-1).fit(Xtr, yp_tr)
        m_mal_ind = RandomForestRegressor(n_estimators=200, criterion="absolute_error", min_samples_leaf=2, max_features=0.5, random_state=100 + fold_i, n_jobs=-1).fit(Xtr, ym_tr)

        pl_mask = (yv_tr >= 55.0)
        X_pl, Z_pl = Xtr[pl_mask], Ztr[pl_mask]
        mu_z_pl = Z_pl.mean(axis=0)
        med_x_pl = np.median(X_pl, axis=0)
        prec_pl = LedoitWolf().fit(Z_pl).precision_
        p02, p98 = np.quantile(Xtr, 0.02, axis=0), np.quantile(Xtr, 0.98, axis=0)

        n_pl = len(X_pl)
        U = np.column_stack([pd.Series(X_pl[:, j]).rank(method="average").values / (n_pl + 1.0) for j in range(p)])
        Zr = norm.ppf(np.clip(U, 1e-4, 1 - 1e-4))
        cov = LedoitWolf().fit(Zr).covariance_
        sd = np.sqrt(np.maximum(np.diag(cov), 1e-8))
        corr = 0.80 * (cov / np.outer(sd, sd)) + 0.20 * np.eye(p)
        L_c = np.linalg.cholesky(corr + 1e-6 * np.eye(p))
        Ug = norm.cdf(rng.standard_normal((400, p)) @ L_c.T)
        cop_pool = np.column_stack([np.quantile(X_pl[:, j], Ug[:, j]) for j in range(p)])

        w_v = m_val_lin.coef_ / (np.linalg.norm(m_val_lin.coef_) + 1e-8)
        w_p = m_pl_lr.coef_[0] / (np.linalg.norm(m_pl_lr.coef_[0]) + 1e-8)
        w_comb = 0.5 * w_v + 0.5 * w_p
        mal_imp_set = set(np.where(m_mal_guard.feature_importances_ > 0)[0].tolist())

        for s_i in held_out:
            x0 = imp.transform(X_raw[s_i : s_i + 1])[0]
            z0 = to_z(x0[None, :])[0]
            m0_g = float(m_mal_guard.predict(x0[None, :])[0])
            m0_i = float(m_mal_ind.predict(x0[None, :])[0])
            v0_i = float(m_val_ind.predict(x0[None, :])[0])

            def score_one(mk, x_cf):
                z_cf = to_z(x_cf[None, :])[0]
                p_opt = float(m_pl_lr.predict_proba(z_cf[None, :])[0, 1])
                v_opt = float(m_val_lin.predict(z_cf[None, :])[0])
                p_ind = float(m_pl_ind.predict_proba(x_cf[None, :])[0, 1])
                v_ind = float(m_val_ind.predict(x_cf[None, :])[0])
                mg = float(m_mal_guard.predict(x_cf[None, :])[0])
                mi = float(m_mal_ind.predict(x_cf[None, :])[0])
                l0 = int(np.sum(np.abs(x_cf - x0) > 1e-5))
                l2 = float(np.linalg.norm(z_cf - z0))
                viol = sum(1 for d_i in def_idx if x_cf[d_i] > x0[d_i] + 1e-5)
                dz = z_cf - mu_z_pl
                mahal = float(np.sqrt(max(0.0, dz @ prec_pl @ dz)) / np.sqrt(p))

                g_safe = int(mg <= m0_g + 1e-3)
                i_safe = int(mi <= m0_i + 1e-3)
                opt_p_pass = int(p_opt >= 0.50)
                ind_p_pass = int(p_ind >= 0.50)
                ind_v50 = int(v_ind >= 50.0)
                ind_v55 = int(v_ind >= 55.0)
                records[mk].append({
                    "l0": l0, "v_ind": v_ind, "dv_ind": v_ind - v0_i, "p_ind": p_ind,
                    "opt_gate_p05": opt_p_pass,
                    "opt_joint_accept": int(l0 > 0 and opt_p_pass == 1 and g_safe == 1 and viol == 0),
                    "indep_gate_p05": ind_p_pass,
                    "indep_val_ge50": ind_v50,
                    "indep_val_ge55": ind_v55,
                    "guard_mal_noninc": g_safe,
                    "indep_mal_noninc": i_safe,
                    "viol": viol,
                    "joint_indep_p05_safe": int(ind_p_pass == 1 and i_safe == 1 and viol == 0),
                    "joint_indep_v55_safe": int(ind_v55 == 1 and i_safe == 1 and viol == 0),
                    "mahal": mahal, "l2": l2,
                })

            score_one("0. Unedited Unpleasant Source (VAL<35)", x0.copy())

            # 1. Dense Copula (screened ONLY with optimizer surrogates)
            pool = cop_pool.copy()
            for d_i in def_idx:
                pool[:, d_i] = np.minimum(pool[:, d_i], x0[d_i])
            Zp = to_z(pool)
            vp = m_val_lin.predict(Zp)
            pp = m_pl_lr.predict_proba(Zp)[:, 1]
            mp = m_mal_guard.predict(pool)
            dz_p = np.linalg.norm(Zp - z0, axis=1)
            sc = pp + 0.02 * vp - 0.15 * np.maximum(0.0, mp - m0_g) - 0.02 * dz_p
            score_one("1. Dense Gaussian Copula (k=206)", pool[int(np.argmax(sc))])

            # 2. Dense Prototype Shift
            best_x, best_sc = x0.copy(), -1e9
            for lam in np.linspace(0.2, 1.0, 17):
                cand = (1.0 - lam) * x0 + lam * med_x_pl
                for d_i in def_idx:
                    cand[d_i] = min(cand[d_i], x0[d_i])
                zc = to_z(cand[None, :])
                vc = float(m_val_lin.predict(zc)[0])
                pc = float(m_pl_lr.predict_proba(zc)[0, 1])
                mc = float(m_mal_guard.predict(cand[None, :])[0])
                s_c = pc + 0.02 * vc - 0.15 * max(0.0, mc - m0_g) - 0.10 * lam
                if s_c > best_sc:
                    best_sc, best_x = s_c, cand
            score_one("2. Dense Prototype Shift (k=206)", best_x)

            # 3-6. Matched-budget Sparse Prototype & Guard Ablations
            dir_v = mu_z_pl - z0
            lev = np.abs(w_comb * dir_v) + 0.25 * np.abs(dir_v)
            for k_b in [10, 20, 40, 80]:
                edit_idx = np.argsort(lev)[::-1][:k_b]
                lb_r = np.minimum(x0[edit_idx], p02[edit_idx])
                ub_r = np.maximum(x0[edit_idx], p98[edit_idx])
                for loc_j, g_j in enumerate(edit_idx):
                    if g_j in def_idx:
                        ub_r[loc_j] = min(ub_r[loc_j], x0[g_j])

                # Same-k Sparse Prototype baseline
                x_sp = x0.copy()
                x_sp[edit_idx] = np.clip(med_x_pl[edit_idx], lb_r, ub_r)
                for d_i in def_idx:
                    x_sp[d_i] = min(x_sp[d_i], x0[d_i])
                score_one(f"3. Sparse Prototype (k={k_b})", x_sp)

                # Bounded L-BFGS-B optimization (surrogate models only)
                x_lo = x0.copy(); x_lo[edit_idx] = lb_r
                x_hi = x0.copy(); x_hi[edit_idx] = ub_r
                z_lo = to_z(x_lo[None, :])[0, edit_idx]
                z_hi = to_z(x_hi[None, :])[0, edit_idx]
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
                x_opt = from_z(z_opt[None, :])[0]
                x_raw_opt = x0.copy(); x_raw_opt[edit_idx] = x_opt[edit_idx]
                for d_i in def_idx:
                    x_raw_opt[d_i] = min(x_raw_opt[d_i], x0[d_i])

                x_unif = apply_dream_guard(x_raw_opt, x0, edit_idx, mal_imp_set, m_mal_guard.predict, "uniform")
                x_sel = apply_dream_guard(x_raw_opt, x0, edit_idx, mal_imp_set, m_mal_guard.predict, "selective_reset")

                score_one(f"4. SMCE No Guard (k={k_b})", x_raw_opt)
                score_one(f"5. SMCE Uniform Guard (k={k_b})", x_unif)
                score_one(f"6. Proposed SMCE Alg. 1 (k={k_b})", x_sel)

    rows = []
    for mk in method_keys:
        dfm = pd.DataFrame(records[mk])
        rows.append({
            "method": mk,
            "mean_L0_edited": float(dfm["l0"].mean()),
            "opt_joint_accept_rate": float(dfm["opt_joint_accept"].mean()),
            "indep_gate_p05_rate": float(dfm["indep_gate_p05"].mean()),
            "indep_mean_valence": float(dfm["v_ind"].mean()),
            "indep_val_ge50_rate": float(dfm["indep_val_ge50"].mean()),
            "indep_val_ge55_rate": float(dfm["indep_val_ge55"].mean()),
            "guard_mal_noninc": float(dfm["guard_mal_noninc"].mean()),
            "indep_mal_noninc": float(dfm["indep_mal_noninc"].mean()),
            "constit_violations": int(dfm["viol"].sum()),
            "joint_indep_p05_safe": float(dfm["joint_indep_p05_safe"].mean()),
            "joint_indep_v55_safe": float(dfm["joint_indep_v55_safe"].mean()),
            "mean_norm_mahal": float(dfm["mahal"].mean()),
            "mean_edit_L2_yj": float(dfm["l2"].mean()),
        })
    return pd.DataFrame(rows)


def main():
    X_raw, Y_raw, Y_std, chem_classes, feat_names, sens_21, L_x_unsup, comps, node_to_mod = load_dream_data(target_p=250)
    print(f"Loaded DREAM Olfaction: n={len(X_raw)}, p={len(feat_names)}, q={len(sens_21)}, modules={len(comps)}")

    df7a_detail, df7a_agg = run_exp7a_skewed_malodor(X_raw, Y_std, sens_21)
    print("\n=== Experiment 7A: DREAM Skewed Malodor Proxies (Mean over 4 Malodors, Exact Split Conformal) ===")
    print(df7a_agg.to_string(index=False))

    df7b_pred, df7b_ord, loco_res, w_mean = run_exp7b_multioutput_ordinal_conformal(X_raw, Y_std, chem_classes)
    print("\n=== Experiment 7B-1: DREAM 21-Target Prediction & Split-Conformal UQ (Unified 5x5 CV) ===")
    print(df7b_pred.to_string(index=False))
    print("Nested stacking mean weights:", w_mean)
    print("\n=== Experiment 7B-2: DREAM Inner-OOF 7-Grade Ordinal Calibration ===")
    print(df7b_ord.to_string(index=False))
    print("\n=== Experiment 7B-3: DREAM LOCO (6 Unseen Chemical Classes, In-Fold Graphs) ===")
    print(json.dumps(loco_res, indent=2))

    df7c_oracle = run_exp7c_oracle_and_deconfounding(X_raw, Y_std, chem_classes, L_x_unsup, comps, node_to_mod)
    print("\n=== Experiment 7C: DREAM Semi-Synthetic Oracle (30 Trials) ===")
    print(df7c_oracle.to_string(index=False))

    df7d_cf = run_exp7d_counterfactual_odor(X_raw, Y_raw, feat_names, sens_21)
    print("\n=== Experiment 7D: Held-Out-Source DREAM Counterfactual Odor Editing (40 Sources, Independent Evaluator) ===")
    print(df7d_cf.to_string(index=False))

    df7a_agg.to_csv(os.path.join(RES_DIR, "exp7_dream_malodor_proxy.csv"), index=False)
    df7b_pred.to_csv(os.path.join(RES_DIR, "exp7_dream_prediction.csv"), index=False)
    df7b_ord.to_csv(os.path.join(RES_DIR, "exp7_dream_ordinal.csv"), index=False)
    df7c_oracle.to_csv(os.path.join(RES_DIR, "exp7_dream_oracle.csv"), index=False)
    df7d_cf.to_csv(os.path.join(RES_DIR, "exp7_dream_counterfactual.csv"), index=False)
    with open(os.path.join(RES_DIR, "exp7_dream_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "protocol": "Unified 5x5 CV; in-fold Spearman L_X & L_Y; exact 80/20 split conformal (marginal & 21-target joint); "
                        "inner-OOF ordinal & stacking; 5-fold held-out source counterfactuals with independent RF+ET evaluator.",
            "n_molecules": int(len(X_raw)), "p_descriptors": int(len(feat_names)), "q_targets": int(len(sens_21)),
            "n_modules": int(len(comps)),
            "malodor_proxy": df7a_agg.to_dict(orient="records"),
            "prediction": df7b_pred.to_dict(orient="records"),
            "stacking_weights_mean": w_mean,
            "ordinal": df7b_ord.to_dict(orient="records"),
            "loco": loco_res,
            "oracle": df7c_oracle.to_dict(orient="records"),
            "counterfactual": df7d_cf.to_dict(orient="records"),
        }, f, indent=2)


if __name__ == "__main__":
    main()
