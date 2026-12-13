"""
Experiment 6: External Benchmark 1 — UCI Wine Quality (n=6,497, p=11, q=1, Red + White)
=======================================================================================
Profile-disjoint validation of prediction and editing:
6A. Prediction, Nested Adaptive Stacking, Profile-Level Split Conformal, and Inner-OOF
    Ordinal Calibration on shared 3 x 5 stratified, profile-grouped outer splits.
6B. Semi-Synthetic Oracle (30 trials, real Wine covariance + Red/White confounding) evaluating
    BOTH feature-level Group-Adjusted Ridge AND our Size-Normalized Module Selector (clustering
    free/total SO2 at |rho| >= 0.70), plus real-data Red/White-adjusted half-sample stability.
6C. Held-Out-Source Sparse Counterfactual Quality Upgrade (100 low-quality wines: 50 Red +
    50 White, q <= 5 -> q >= 6.5) via 5-fold held-out source splits:
    - Each held-out source profile is excluded from both optimizer surrogate models and a
      separate independent frozen evaluator (RandomForest + GradientBoosting, never used inside
      the optimizer).
    - Benchmarks dense baselines, same-k Sparse Prototype baseline, and Proposed SMCE.
    - Explicitly separates: optimizer-gate pass, independent-evaluator target attainment
      (q_hat >= 6.5), wine-color preservation (labeled explicitly as color classification, NOT
      defect safety), hard enological bound violations (3 bounds: VA, chlorides, total SO2),
      and joint success (= independent q_hat >= 6.5 AND color preserved AND 0 violations).
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import spearmanr, norm
from scipy.optimize import minimize
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, ExtraTreesClassifier,
    RandomForestClassifier, GradientBoostingRegressor,
)
from sklearn.covariance import LedoitWolf
from sklearn.metrics import mean_absolute_error, mean_squared_error, recall_score
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakfree_protocol import (
    spearman_matrix, outer_fold_bank, combine_banks, conformal_quantile, simplex_weights
)

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINE_DIR = os.path.join(PROJECT_DIR, "data", "external", "wine_quality")
RES_DIR = os.path.join(PROJECT_DIR, "results")


def load_wine():
    red = pd.read_csv(os.path.join(WINE_DIR, "winequality-red.csv"), sep=";")
    white = pd.read_csv(os.path.join(WINE_DIR, "winequality-white.csv"), sep=";")
    red["wine_type"] = 0
    white["wine_type"] = 1
    df = pd.concat([red, white], ignore_index=True)
    feat_cols = [c for c in df.columns if c not in ("quality", "wine_type")]
    X = df[feat_cols].values.astype(float)
    y = df["quality"].values.astype(float)
    wtype = df["wine_type"].values.astype(int)
    return X, y, wtype, feat_cols


def profile_maxima(values, groups):
    """One maximum residual per exact physicochemical profile."""
    _, inverse = np.unique(groups, return_inverse=True)
    maxima = np.zeros(int(inverse.max()) + 1)
    np.maximum.at(maxima, inverse, values)
    return maxima


def run_exp6a_prediction_ordinal_conformal(X, y, groups):
    y_int = y.astype(int)
    n_rep = 3
    splits = [
        split
        for seed in range(42, 42 + n_rep)
        for split in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y_int, groups)
    ]

    def median_fn(tr, ev):
        return np.full(len(ev), np.median(y[tr]))

    def ridge_fn(tr, ev):
        sc = StandardScaler()
        return Ridge(alpha=50.0).fit(sc.fit_transform(X[tr]), y[tr]).predict(sc.transform(X[ev]))

    def pls_fn(tr, ev):
        sc = StandardScaler()
        return PLSRegression(n_components=7).fit(sc.fit_transform(X[tr]), y[tr]).predict(sc.transform(X[ev])).ravel()

    def rf_fn(tr, ev):
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(X[tr], y[tr]).predict(X[ev])

    def et_fn(tr, ev):
        return ExtraTreesRegressor(n_estimators=250, min_samples_leaf=1, random_state=42, n_jobs=-1).fit(X[tr], y[tr]).predict(X[ev])

    def xgb_l2_fn(tr, ev):
        return XGBRegressor(
            n_estimators=250, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=2.0, random_state=42, verbosity=0, n_jobs=2
        ).fit(X[tr], y[tr]).predict(X[ev])

    def xgb_l1_fn(tr, ev):
        return XGBRegressor(
            objective="reg:absoluteerror", n_estimators=250, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbosity=0, n_jobs=2
        ).fit(X[tr], y[tr]).predict(X[ev])

    base_specs = [
        ("Training Median", median_fn, False),
        ("Plain Ridge", ridge_fn, False),
        ("PLS-R (7 comps)", pls_fn, False),
        ("Random Forest (200)", rf_fn, True),
        ("ExtraTrees (250)", et_fn, True),
        ("XGBoost-L2", xgb_l2_fn, True),
        ("XGBoost-L1", xgb_l1_fn, False),
    ]
    ET, RF, XGB = "ExtraTrees (250)", "Random Forest (200)", "XGBoost-L2"

    banks = {name: [] for name, _, _ in base_specs}
    for fi, (tr, te) in enumerate(splits):
        for name, fn, need_inner in base_specs:
            banks[name].append(outer_fold_bank(
                fn, tr, te, cal_frac=0.20, n_inner=3, seed=fi, need_inner=need_inner, groups=groups,
            ))
        print(f"  Exp 6A fold {fi + 1}/15 done", flush=True)

    # Fixed Blend & Nested Adaptive Stacking on the EXACT SAME 3x5 outer folds!
    banks["Fixed Blend (0.45 ET + 0.30 RF + 0.25 XGB)"] = [
        combine_banks([banks[ET][i], banks[RF][i], banks[XGB][i]], [0.45, 0.30, 0.25]) for i in range(len(splits))
    ]
    stack_w = []
    stack_banks = []
    for i in range(len(splits)):
        be, br, bx = banks[ET][i], banks[RF][i], banks[XGB][i]
        w = simplex_weights([be["P_in"], br["P_in"], bx["P_in"]], y[be["prop"]][:, None], n_grid=21)
        stack_w.append(w)
        stack_banks.append(combine_banks([be, br, bx], list(w)))
    banks["Nested Adaptive Stacking (ET, RF, XGB)"] = stack_banks

    rows = []
    for name, blist in banks.items():
        P_full = np.full((n_rep, len(y)), np.nan)
        row_covs, profile_covs, widths = [], [], []
        for i, (tr, te) in enumerate(splits):
            b = blist[i]
            P_full[i // 5, te] = b["P_te"].ravel()
            cal = b["cal"]
            cal_resid = np.abs(y[cal] - b["P_cal"].ravel())
            test_resid = np.abs(y[te] - b["P_te_prop"].ravel())
            radius = conformal_quantile(profile_maxima(cal_resid, groups[cal]), alpha=0.10)
            row_covs.append(float(np.mean(test_resid <= radius)))
            profile_covs.append(float(np.mean(profile_maxima(test_resid, groups[te]) <= radius)))
            widths.append(2.0 * radius)
        if not np.all(np.isfinite(P_full)):
            raise RuntimeError("Every Wine row must have one prediction per outer CV repeat")
        maes = [mean_absolute_error(y, P_full[r]) for r in range(n_rep)]
        rmses = [np.sqrt(mean_squared_error(y, P_full[r])) for r in range(n_rep)]
        sps = [0.0 if np.isnan(spearmanr(y, P_full[r])[0]) else spearmanr(y, P_full[r])[0] for r in range(n_rep)]
        rows.append({
            "model": name,
            "mae": float(np.mean(maes)),
            "mae_std": float(np.std(maes)),
            "rmse": float(np.mean(rmses)),
            "spearman": float(np.mean(sps)),
            "split_conf90_cov": float(np.mean(row_covs)),
            "split_conf90_profile_cov": float(np.mean(profile_covs)),
            "split_conf90_width": float(np.mean(widths)),
        })
    pred_df = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    W = np.array(stack_w)
    w_mean = {"ET": float(W[:, 0].mean()), "RF": float(W[:, 1].mean()), "XGB": float(W[:, 2].mean())}

    # Strictly Leak-Free Inner-OOF Ordinal Tail Calibration (grades 3..9)
    ord_rows = []
    for bname, mkey in [("Random Forest", RF), ("Nested Adaptive Stacking", "Nested Adaptive Stacking (ET, RF, XGB)")]:
        blist = banks[mkey]
        for mode in ["naive_round", "variance_calibrated", "quantile_calibrated"]:
            gt_rep, gp_rep = [[] for _ in range(n_rep)], [[] for _ in range(n_rep)]
            for i, (tr, te) in enumerate(splits):
                b = blist[i]
                P = b["P_te"].ravel()
                if mode == "naive_round":
                    gp = np.clip(np.rint(P), 3, 9).astype(int)
                elif mode == "quantile_calibrated":
                    tr_cprobs = [np.mean(y_int[b["prop"]] <= g) for g in range(3, 9)]
                    cuts = np.quantile(b["P_in"].ravel(), tr_cprobs)
                    gp = 3 + np.digitize(P, cuts)
                else:
                    yp = y[b["prop"]]
                    pin = b["P_in"].ravel()
                    scale = 0.70 * (yp.std() / max(pin.std(), 1e-6)) + 0.30
                    P_adj = yp.mean() + scale * (P - pin.mean())
                    gp = np.clip(np.rint(P_adj), 3, 9).astype(int)
                gt_rep[i // 5].append(y_int[te]); gp_rep[i // 5].append(gp)
            exact, w1, mrec, r_low, r_g8, r_g9 = [], [], [], [], [], []
            for r in range(n_rep):
                gt, gp = np.concatenate(gt_rep[r]), np.concatenate(gp_rep[r])
                exact.append(np.mean(gp == gt))
                w1.append(np.mean(np.abs(gp - gt) <= 1))
                recs = recall_score(gt, gp, labels=list(range(3, 10)), average=None, zero_division=0)
                mrec.append(np.mean(recs))
                r_low.append(np.mean(gp[gt <= 4] <= 4))
                r_g8.append(recs[5])
                r_g9.append(recs[6])
            ord_rows.append({
                "backbone": bname, "calibration": mode,
                "exact_hit": float(np.mean(exact)), "within1_hit": float(np.mean(w1)),
                "macro_recall_7": float(np.mean(mrec)), "recall_low_3_4": float(np.mean(r_low)),
                "recall_g8": float(np.mean(r_g8)), "recall_g9": float(np.mean(r_g9)),
            })

    fold_sizes = [
        {
            "test_rows": int(len(te)),
            "test_profiles": int(np.unique(groups[te]).size),
            "calibration_profiles": int(np.unique(groups[b["cal"]]).size),
        }
        for (_, te), b in zip(splits, banks[ET])
    ]
    return pred_df, pd.DataFrame(ord_rows), w_mean, fold_sizes


def run_exp6b_deconfounding_and_oracle(X, y, wtype, feat_cols):
    """
    Evaluates BOTH feature-level Group-Adjusted Ridge AND Size-Normalized Module Selector
    (with Wine feature modules at |rho| >= 0.70, where free/total SO2 merge -> 10 modules).
    """
    yj = PowerTransformer(method="yeo-johnson", standardize=True)
    Xz = yj.fit_transform(X)
    n, p = Xz.shape

    # Unsupervised feature-only Spearman graph & modules at |rho| >= 0.70
    R_x = spearman_matrix(X)
    np.fill_diagonal(R_x, 0.0)
    G = nx.Graph(); G.add_nodes_from(range(p))
    for i in range(p):
        for j in range(i + 1, p):
            if abs(R_x[i, j]) >= 0.70:
                G.add_edge(i, j)
    comps = [sorted(list(c)) for c in nx.connected_components(G)]
    node_to_mod = {nd: mid for mid, comp in enumerate(comps) for nd in comp}

    def color_orth(X_in, y_in, wt):
        Xo, yo = X_in.copy(), y_in.copy()
        for c in (0, 1):
            m = (wt == c)
            Xo[m] -= X_in[m].mean(axis=0)
            yo[m] -= y_in[m].mean(axis=0)
        return Xo, yo

    rng = np.random.default_rng(2026)
    methods = [
        "1. Marginal Spearman",
        "2. Plain Ridge (Baseline)",
        "3. ExtraTrees Imp.",
        "4. Group-Adjusted Ridge (DML)",
        "5. Proposed: Group-Adjusted + Size-Norm Module",
    ]
    rec = {m: {"prec3": [], "fdr3": []} for m in methods}

    for trial in range(30):
        idx = rng.choice(n, size=800, replace=False)
        Xs, ws = Xz[idx], wtype[idx]
        # Draw 3 true signal features from 3 distinct modules so module-level and feature-level evaluations are well-defined
        chosen_mods = rng.choice(len(comps), size=3, replace=False)
        true_feats = [int(rng.choice(comps[m])) for m in chosen_mods]
        true_set = set(true_feats)
        true_mods = set(int(m) for m in chosen_mods)

        beta = np.zeros(p)
        for j in true_feats:
            beta[j] = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 0.9)
        sig = Xs @ beta
        sig = sig / (np.std(sig) + 1e-8)
        conf = np.where(ws == 1, 1.6, -1.6)
        ys = sig + conf + rng.normal(0.0, 0.7, size=len(idx))

        def eval_mod_top3(node_scores, is_mod=False):
            if is_mod:
                t3 = set(np.argsort(node_scores)[::-1][:3].tolist())
            else:
                # Map top-3 distinct modules reached by node ranking (matches Beer/DREAM oracle convention!)
                order = np.argsort(node_scores)[::-1]
                t3 = set()
                for f_i in order:
                    t3.add(node_to_mod[int(f_i)])
                    if len(t3) == 3:
                        break
            pr = len(t3 & true_mods) / 3.0
            return pr, 1.0 - pr

        sp = np.array([abs(spearmanr(Xs[:, j], ys)[0]) for j in range(p)])
        w_r = np.abs(Ridge(alpha=50.0).fit(Xs, ys).coef_)
        w_et = ExtraTreesRegressor(n_estimators=80, random_state=trial, n_jobs=-1).fit(Xs, ys).feature_importances_
        Xo, yo = color_orth(Xs, ys[:, None], ws)
        w_dml = np.abs(Ridge(alpha=50.0).fit(Xo, yo.ravel()).coef_)
        mod_sc = np.array([np.max(w_dml[c]) for c in comps])

        for mname, sc, is_m in [
            (methods[0], sp, False),
            (methods[1], w_r, False),
            (methods[2], w_et, False),
            (methods[3], w_dml, False),
            (methods[4], mod_sc, True),
        ]:
            pr, fd = eval_mod_top3(sc, is_mod=is_m)
            rec[mname]["prec3"].append(pr)
            rec[mname]["fdr3"].append(fd)

    oracle_df = pd.DataFrame([
        {"method": m, "Prec@3": float(np.mean(rec[m]["prec3"])), "FDR@3": float(np.mean(rec[m]["fdr3"]))}
        for m in methods
    ])

    # Part 2: Real Wine Quality Group-Adjusted Stability (identical Ridge alpha=50 on both raw and adjusted!)
    raw_cnt = np.zeros(p)
    dml_cnt = np.zeros(p)
    for _ in range(25):
        perm = rng.permutation(n)
        for half in (perm[: n // 2], perm[n // 2 :]):
            Xh, yh, wh = Xz[half], y[half], wtype[half]
            wr = np.abs(Ridge(alpha=50.0).fit(Xh, yh).coef_)
            Xho, yho = color_orth(Xh, yh[:, None], wh)
            wd = np.abs(Ridge(alpha=50.0).fit(Xho, yho.ravel()).coef_)
            raw_cnt[np.argsort(wr)[::-1][:3]] += 1
            dml_cnt[np.argsort(wd)[::-1][:3]] += 1
    coef_raw = Ridge(alpha=50.0).fit(Xz, y).coef_
    Xo_all, yo_all = color_orth(Xz, y[:, None], wtype)
    coef_dml = Ridge(alpha=50.0).fit(Xo_all, yo_all.ravel()).coef_

    attr_df = pd.DataFrame({
        "feature": feat_cols,
        "coef_raw": coef_raw,
        "coef_dml": coef_dml,
        "pi_raw_top3": raw_cnt / 50.0,
        "pi_dml_top3": dml_cnt / 50.0,
        "abs_coef_shift": np.abs(coef_dml) - np.abs(coef_raw),
    }).sort_values("pi_dml_top3", ascending=False).reset_index(drop=True)

    return oracle_df, attr_df, len(comps)


def run_exp6c_counterfactual_upgrade(X, y, wtype, feat_cols, groups):
    """
    Held-out-source 5-fold counterfactual upgrade (100 low-quality wines: 50 Red + 50 White, q <= 5)
    evaluated by a strictly separate independent frozen evaluator (RandomForest + GradientBoosting)
    that NEVER sees the held-out source fold and is NEVER used inside the optimizer.
    """
    rng = np.random.default_rng(42)
    red_low = rng.choice(np.where((wtype == 0) & (y <= 5))[0], size=50, replace=False)
    white_low = rng.choice(np.where((wtype == 1) & (y <= 5))[0], size=50, replace=False)
    src_idx = np.concatenate([red_low, white_low])
    if np.unique(groups[src_idx]).size != len(src_idx):
        raise ValueError("Expected the prespecified Wine source rows to have distinct profiles")

    va_i = feat_cols.index("volatile acidity")
    so2_i = feat_cols.index("total sulfur dioxide")
    chl_i = feat_cols.index("chlorides")
    p = len(feat_cols)

    def defect_ub(x0):
        return {va_i: float(x0[va_i]), so2_i: float(max(x0[so2_i], 160.0)), chl_i: float(x0[chl_i])}

    method_keys = [
        "0. Unedited Low-Quality Source (q<=5)",
        "1. Dense Gaussian Copula (k=11)",
        "2. Dense Prototype Shift (k=11)",
    ]
    for k_b in [3, 5, 7]:
        method_keys.append(f"3. Sparse Prototype (k={k_b})")
        method_keys.append(f"4. Proposed SMCE (k={k_b})")

    records = {mk: [] for mk in method_keys}
    kf_src = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_sizes = []

    for fold_i, (_, te_pos) in enumerate(kf_src.split(src_idx)):
        held_out_global = src_idx[te_pos]
        held_profiles = groups[held_out_global]
        tr_mask = ~np.isin(groups, held_profiles)
        if np.intersect1d(groups[tr_mask], held_profiles).size:
            raise RuntimeError("Training contains a held-out Wine source profile")
        fold_sizes.append({
            "test_sources": int(len(held_out_global)),
            "additional_profile_matches_removed": int((~tr_mask).sum() - len(held_out_global)),
        })
        Xtr, ytr, wtr = X[tr_mask], y[tr_mask], wtype[tr_mask]

        # --- Optimizer Surrogate Models (strictly excluding held_out_global!) ---
        yj = PowerTransformer(method="yeo-johnson", standardize=True)
        Ztr = yj.fit_transform(Xtr)
        m_lin_q = Ridge(alpha=50.0).fit(Ztr, ytr)
        m_cls_hi = LogisticRegression(C=1.0, max_iter=500).fit(Ztr, (ytr >= 7).astype(int))
        m_col_opt = LogisticRegression(C=1.0, max_iter=500).fit(Ztr, wtr)

        # --- Independent Frozen Evaluator (distinct model families; strictly excluding held_out_global!) ---
        m_eval_rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=100 + fold_i, n_jobs=-1).fit(Xtr, ytr)
        m_eval_gb = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=100 + fold_i).fit(Xtr, ytr)
        m_eval_col = ExtraTreesClassifier(n_estimators=200, random_state=100 + fold_i, n_jobs=-1).fit(Xtr, wtr)

        def opt_pred(X_in):
            Z_in = yj.transform(X_in)
            return m_lin_q.predict(Z_in), m_cls_hi.predict_proba(Z_in)[:, 1]

        def indep_eval(X_in):
            q_ind = 0.50 * m_eval_rf.predict(X_in) + 0.50 * m_eval_gb.predict(X_in)
            col_ind = m_eval_col.predict(X_in)
            return q_ind, col_ind

        # Per-color centroids, bounds, Copula strictly on Xtr
        col_info = {}
        for c in (0, 1):
            m_all = (wtr == c)
            m_hi = (wtr == c) & (ytr >= 7)
            X_hi, Z_hi = Xtr[m_hi], Ztr[m_hi]
            lw = LedoitWolf().fit(Z_hi)
            n_h = len(X_hi)
            U = np.column_stack([pd.Series(X_hi[:, j]).rank(method="average").values / (n_h + 1.0) for j in range(p)])
            Zr = norm.ppf(np.clip(U, 1e-4, 1 - 1e-4))
            cov = LedoitWolf().fit(Zr).covariance_
            sd = np.sqrt(np.maximum(np.diag(cov), 1e-8))
            corr = 0.85 * (cov / np.outer(sd, sd)) + 0.15 * np.eye(p)
            L_c = np.linalg.cholesky(corr + 1e-6 * np.eye(p))
            U_gen = norm.cdf(rng.standard_normal((400, p)) @ L_c.T)
            pool = np.column_stack([np.quantile(X_hi[:, j], U_gen[:, j]) for j in range(p)])
            col_info[c] = {
                "mu_z": Z_hi.mean(axis=0), "med_x": np.median(X_hi, axis=0),
                "p02": np.quantile(Xtr[m_all], 0.02, axis=0), "p98": np.quantile(Xtr[m_all], 0.98, axis=0),
                "prec": lw.precision_, "pool": pool,
            }

        w_q = m_lin_q.coef_ / (np.linalg.norm(m_lin_q.coef_) + 1e-8)
        w_hi = m_cls_hi.coef_[0] / (np.linalg.norm(m_cls_hi.coef_[0]) + 1e-8)
        w_sens = 0.5 * w_q + 0.5 * w_hi

        for s_i in held_out_global:
            x0, c = X[s_i], int(wtype[s_i])
            z0 = yj.transform(x0[None, :])[0]
            ub = defect_ub(x0)
            ci = col_info[c]
            q0_ind, _ = indep_eval(x0[None, :])
            q0_ind = float(q0_ind[0])

            def score_one(mk, x_cf):
                q_opt, p_opt = opt_pred(x_cf[None, :])
                q_ind, col_ind = indep_eval(x_cf[None, :])
                z_cf = yj.transform(x_cf[None, :])[0]
                l0 = int(np.sum(np.abs(x_cf - x0) > 1e-5))
                l2 = float(np.linalg.norm(z_cf - z0))
                viol = sum(1 for k_i, u in ub.items() if x_cf[k_i] > u + 1e-5)
                dz = z_cf - ci["mu_z"]
                mahal = float(np.sqrt(max(0.0, dz @ ci["prec"] @ dz)) / np.sqrt(p))
                opt_pass = int(float(q_opt[0]) >= 6.5)
                ind_pass = int(float(q_ind[0]) >= 6.5)
                col_ok = int(int(col_ind[0]) == c)
                cand_joint_ok = int(ind_pass == 1 and col_ok == 1 and viol == 0)
                has_abstain = ("Proposed SMCE" in mk)
                emitted = int(l0 > 0 and opt_pass == 1 and viol == 0) if has_abstain else 1
                deliv_joint_ok = int(emitted == 1 and cand_joint_ok == 1)
                records[mk].append({
                    "l0": l0, "q_ind": float(q_ind[0]), "dq_ind": float(q_ind[0]) - q0_ind,
                    "opt_pass": opt_pass, "ind_pass": ind_pass, "col_ok": col_ok,
                    "viol": viol, "cand_joint_ok": cand_joint_ok, "deliv_joint_ok": deliv_joint_ok,
                    "mahal": mahal, "l2": l2,
                })

            score_one("0. Unedited Low-Quality Source (q<=5)", x0.copy())

            # 1. Dense Copula (screened ONLY with optimizer surrogate!)
            pool = ci["pool"].copy()
            for k_i, u in ub.items():
                pool[:, k_i] = np.minimum(pool[:, k_i], u)
            qp, pp = opt_pred(pool)
            dz_p = np.linalg.norm(yj.transform(pool) - z0, axis=1)
            score_one("1. Dense Gaussian Copula (k=11)", pool[int(np.argmax(qp + 0.8 * pp - 0.10 * dz_p))])

            # 2. Dense Prototype Shift
            best_x, best_sc = x0.copy(), -1e9
            for lam in np.linspace(0.2, 1.0, 17):
                cand = (1.0 - lam) * x0 + lam * ci["med_x"]
                for k_i, u in ub.items():
                    cand[k_i] = min(cand[k_i], u)
                qc, pc = opt_pred(cand[None, :])
                sc = float(qc[0] + 0.8 * pc[0] - 0.35 * lam)
                if sc > best_sc:
                    best_sc, best_x = sc, cand
            score_one("2. Dense Prototype Shift (k=11)", best_x)

            # 3 & 4. Same-k Sparse Prototype vs Proposed SMCE
            dir_v = ci["mu_z"] - z0
            lev = np.abs(w_sens * dir_v) + 0.25 * np.abs(dir_v)
            for k_b in [3, 5, 7]:
                edit_idx = np.argsort(lev)[::-1][:k_b]
                lb_r = np.minimum(x0[edit_idx], ci["p02"][edit_idx])
                ub_r = np.maximum(x0[edit_idx], ci["p98"][edit_idx])
                for loc_j, g_j in enumerate(edit_idx):
                    if g_j in ub:
                        ub_r[loc_j] = min(ub_r[loc_j], ub[g_j])

                # Same-k Sparse Prototype baseline
                x_sp = x0.copy()
                x_sp[edit_idx] = np.clip(ci["med_x"][edit_idx], lb_r, ub_r)
                for k_i, u in ub.items():
                    x_sp[k_i] = min(x_sp[k_i], u)
                score_one(f"3. Sparse Prototype (k={k_b})", x_sp)

                # Proposed SMCE
                x_lo = x0.copy(); x_lo[edit_idx] = lb_r
                x_hi = x0.copy(); x_hi[edit_idx] = ub_r
                z_lo = yj.transform(x_lo[None, :])[0, edit_idx]
                z_hi = yj.transform(x_hi[None, :])[0, edit_idx]
                b_lo, b_hi = np.minimum(z_lo, z_hi), np.maximum(z_lo, z_hi)
                bounds = list(zip(b_lo, b_hi))
                z_init = np.clip(z0[edit_idx] + 0.7 * (ci["mu_z"][edit_idx] - z0[edit_idx]), b_lo, b_hi)

                def obj(z_sub):
                    zf = z0.copy(); zf[edit_idx] = z_sub
                    q_lin = float(m_lin_q.predict(zf[None, :])[0])
                    p_lin = float(m_cls_hi.predict_proba(zf[None, :])[0, 1])
                    p_c = float(m_col_opt.predict_proba(zf[None, :])[0, c])
                    dz = zf - ci["mu_z"]
                    man = 0.08 * float(dz @ ci["prec"] @ dz) / p
                    prox = 0.06 * float(np.mean((z_sub - z0[edit_idx]) ** 2))
                    return -0.7 * q_lin - 1.2 * np.log(max(p_lin, 1e-5)) - 0.5 * np.log(max(p_c, 1e-5)) + man + prox

                res = minimize(obj, z_init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
                z_opt = z0.copy(); z_opt[edit_idx] = res.x
                x_opt = yj.inverse_transform(z_opt[None, :])[0]
                x_cand = x0.copy(); x_cand[edit_idx] = x_opt[edit_idx]
                for k_i, u in ub.items():
                    x_cand[k_i] = min(x_cand[k_i], u)
                score_one(f"4. Proposed SMCE (k={k_b})", x_cand)

    rows = []
    for mk in method_keys:
        dfm = pd.DataFrame(records[mk])
        rows.append({
            "method": mk,
            "mean_L0_edited": float(dfm["l0"].mean()),
            "opt_gate_ge6.5_rate": float(dfm["opt_pass"].mean()),
            "indep_mean_quality": float(dfm["q_ind"].mean()),
            "indep_delta_quality": float(dfm["dq_ind"].mean()),
            "indep_ge6.5_rate": float(dfm["ind_pass"].mean()),
            "indep_color_pres_rate": float(dfm["col_ok"].mean()),
            "hard_bound_violations": int(dfm["viol"].sum()),
            "cand_joint_indep_success": float(dfm["cand_joint_ok"].mean()),
            "deliv_joint_indep_success": float(dfm["deliv_joint_ok"].mean()),
            "joint_indep_success": float(dfm["deliv_joint_ok"].mean()),
            "mean_norm_mahal": float(dfm["mahal"].mean()),
            "mean_edit_L2_yj": float(dfm["l2"].mean()),
        })
    return pd.DataFrame(rows), fold_sizes


def main():
    X, y, wtype, feat_cols = load_wine()
    profiles, groups = np.unique(X, axis=0, return_inverse=True)
    print(f"Loaded UCI Wine Quality: n={len(y)}, p={len(feat_cols)}, Red={(wtype==0).sum()}, White={(wtype==1).sum()}")

    pred_df, ord_df, w_mean, pred_folds = run_exp6a_prediction_ordinal_conformal(X, y, groups)
    print("\n=== Experiment 6A: UCI Wine Prediction & Profile-Level Split Conformal (3x5 CV) ===")
    print(pred_df.to_string(index=False))
    print("Nested stacking mean weights:", w_mean)
    print("\n=== Experiment 6A-2: Inner-OOF 7-Grade (3..9) Ordinal Tail Calibration ===")
    print(ord_df.to_string(index=False))

    oracle_df, attr_df, n_mods = run_exp6b_deconfounding_and_oracle(X, y, wtype, feat_cols)
    print(f"\n=== Experiment 6B-1: Wine Semi-Synthetic Oracle (30 Trials, {n_mods} modules at |rho|>=0.70) ===")
    print(oracle_df.to_string(index=False))
    print("\n=== Experiment 6B-2: Real Wine Attribution (Raw vs Color-Adjusted, Penalty-Matched) ===")
    print(attr_df.to_string(index=False))

    cf_df, cf_folds = run_exp6c_counterfactual_upgrade(X, y, wtype, feat_cols, groups)
    print("\n=== Experiment 6C: Held-Out-Source Sparse Wine Quality Upgrade (100 Wines, Independent Frozen Evaluator) ===")
    print(cf_df.to_string(index=False))

    pred_df.to_csv(os.path.join(RES_DIR, "exp6_wine_prediction.csv"), index=False)
    ord_df.to_csv(os.path.join(RES_DIR, "exp6_wine_ordinal.csv"), index=False)
    oracle_df.to_csv(os.path.join(RES_DIR, "exp6_wine_oracle.csv"), index=False)
    attr_df.to_csv(os.path.join(RES_DIR, "exp6_wine_attribution.csv"), index=False)
    cf_df.to_csv(os.path.join(RES_DIR, "exp6_wine_counterfactual.csv"), index=False)
    with open(os.path.join(RES_DIR, "exp6_wine_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "protocol": "3x5 stratified-group CV (seeds 42, 43, 44); 20% profile-group calibration "
                        "and max absolute residual per profile; grouped 3-fold inner-OOF cutpoints and stacking; "
                        "5-fold counterfactuals excluding source profiles from all fits with a separate RF+GB+ET evaluator.",
            "n_unique_profiles": int(len(profiles)),
            "prediction_folds": pred_folds,
            "counterfactual_folds": cf_folds,
            "prediction": pred_df.to_dict(orient="records"),
            "stacking_weights_mean": w_mean,
            "ordinal": ord_df.to_dict(orient="records"),
            "oracle": oracle_df.to_dict(orient="records"),
            "n_modules": n_mods,
            "attribution": attr_df.to_dict(orient="records"),
            "counterfactual": cf_df.to_dict(orient="records"),
        }, f, indent=2)


if __name__ == "__main__":
    main()
