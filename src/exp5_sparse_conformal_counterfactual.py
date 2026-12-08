"""
Experiment 5: Leave-One-Source-Out Sparse Manifold-Constrained Editing (SMCE, Algorithm 1)
==========================================================================================
Zero-leakage evaluation of defect-constrained sparse counterfactual candidate generation
across 11 distinct Pils/Lager source beers x 4 target styles (Tripel, Blond, Hoppy, Kriek)
= 44 editing requests.

Leak-free protocol & ablations:
1. Leave-One-Source-Out (LOSO): For each source beer `s`, ALL preprocessing (imputation,
   Yeo-Johnson), target centroids, Ledoit-Wolf precision, empirical [p02, p98] bounds,
   optimizer surrogate models, AND independent frozen evaluators are fitted strictly on
   the remaining 249 beers (`D \ {s}`). Source `s` NEVER enters any fitted model.
2. Decoupled Optimizer vs. Independent Frozen Evaluator:
   - Optimizer surrogate (linear YJ Shrinkage-LDA + LogisticRegression, XGB-L1 hop guard).
   - Independent frozen evaluator (NEVER used during optimization; distinct model families):
       * Style gate: ExtraTreesClassifier (400) + RandomForestClassifier (300) on raw space
       * Defect proxy: RandomForestRegressor (L1 / absolute_error, 200 trees) on 77 hop features
       * Sensory profile: ExtraTreesRegressor (250 trees) on all 50 sensory targets
3. Matched-Budget Same-k Baselines & Guard Ablations (identical k, bounds, evaluator):
   - Sparse Prototype Baseline (top-k leverage moved toward target centroid, projected)
   - SMCE (No Guard): bounded sparse optimization without defect guard
   - SMCE (Uniform Guard): uniform damping alpha in {0.5, 0.25, 0.0} on all edited hop features
   - Proposed SMCE (Algorithm 1: Selective Coordinate-Wise Guard + Explicit Full Reset)
   - Dense references: Dense Gaussian Copula (k=225) and Dense Prototype Shift (k=225)
4. Post-Reset Re-Check & Explicitly Separated Metrics:
   - Optimizer Top-1 gate pass (re-checked AFTER reset; failures count as abstained/failed)
   - Independent evaluator Top-1 and Top-3 target attainment
   - Guard proxy (XGB-L1) non-worsening rate AND Independent proxy (RF-L1) non-worsening rate
   - Exact hard chemical-bound violations across 9 defect compounds
   - Joint success rates (Simultaneous target + proxy non-worsening + 0 violations)
   - Source-clustered mean +/- SD and 95% bootstrap CI over the 11 independent source beers
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PowerTransformer, LabelEncoder
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import (
    ExtraTreesClassifier, RandomForestClassifier,
    ExtraTreesRegressor, RandomForestRegressor,
)
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "raw")
RES_DIR = os.path.join(PROJECT_DIR, "results")

DROP_COLS = [
    "kcalperc", "esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum",
    "X3.methyl.2.butenal"
]

DEFECT_THRESHOLDS_1CSV = {
    "DMS": np.log10(19.0),
    "X2.3.butanedione": 0.09,
    "X4VG": np.log10(0.2),
    "acetaldehyde": np.log10(50.0),
    "H2S": np.log10(3.5),
    "DES": np.log10(1.2),
    "SO2.mg.L.": np.log10(11.0),
    "X.E..2.nonenal": None,
    "MeSH": None,
}

TARGET_STYLES = ["Tripel", "Blond", "Hoppy", "Kriek"]


def load_all():
    df1 = pd.read_csv(os.path.join(DATA_DIR, "1.csv"))
    df4 = pd.read_csv(os.path.join(DATA_DIR, "4.csv"))
    st = pd.read_excel(os.path.join(DATA_DIR, "8.xlsx"), sheet_name="Sensory thresholds")

    meta = {"beer", "beer_id", "tasting_category_fine"}
    feat_225 = [c for c in df1.columns if c not in meta and c not in DROP_COLS]
    sens_50 = [c for c in df4.columns if c not in meta]

    X_raw_nan = df1[feat_225].values.astype(float)
    Y_sens = df4[sens_50].values.astype(float)
    styles = df1["tasting_category_fine"].values
    beers = df1["beer"].values

    hops_idx = [feat_225.index(c) for c in st.loc[st["origin_paper"] == "Hops", "field_name_R"] if c in feat_225]
    defect_idx = {c: feat_225.index(c) for c in DEFECT_THRESHOLDS_1CSV if c in feat_225}
    short_map = dict(zip(st["field_name_R"], st["chemical_name_short"]))
    origin_map = dict(zip(st["field_name_R"], st["origin_paper"]))
    return X_raw_nan, Y_sens, styles, beers, feat_225, sens_50, hops_idx, defect_idx, short_map, origin_map


def defect_upper_bounds(x0, defect_idx):
    ub = {}
    for cname, idx in defect_idx.items():
        thr = DEFECT_THRESHOLDS_1CSV[cname]
        ub[idx] = float(x0[idx]) if thr is None else float(max(x0[idx], thr))
    return ub


def check_defect_violations(x_new, ub_dict, tol=1e-6):
    return sum(1 for idx, u in ub_dict.items() if x_new[idx] > u + tol)


def fit_style_copula_samples(X_tr, styles_tr, target_style, n_samples=400, seed=42):
    rng = np.random.default_rng(seed)
    X_st = X_tr[styles_tr == target_style]
    n_s, p = X_st.shape
    U = np.column_stack([pd.Series(X_st[:, j]).rank(method="average").values / (n_s + 1.0) for j in range(p)])
    Z = norm.ppf(np.clip(U, 1e-4, 1 - 1e-4))
    cov = LedoitWolf().fit(Z).covariance_
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-8))
    corr = 0.8 * (cov / np.outer(sd, sd)) + 0.2 * np.eye(p)
    L = np.linalg.cholesky(corr + 1e-6 * np.eye(p))
    U_gen = norm.cdf(rng.standard_normal((n_samples, p)) @ L.T)
    return np.column_stack([np.quantile(X_st[:, j], U_gen[:, j]) for j in range(p)])


def fit_loso_models(X_tr_nan, Y_tr, styles_tr, hops_idx, sens_50, le, seed=42):
    """
    Fits BOTH optimizer surrogate models AND strictly separate independent frozen evaluators
    using ONLY the 249 training beers `D \ {s}`.
    """
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(X_tr_nan)
    y_cls = le.transform(styles_tr)
    stale_col = sens_50.index("stale_hops")
    y_stale = Y_tr[:, stale_col]

    # --- A. OPTIMIZER SURROGATE MODELS (used inside SMCE search & guard) ---
    yj = PowerTransformer(method="yeo-johnson", standardize=True)
    Z_tr = yj.fit_transform(X_tr)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Z_tr, y_cls)
    lr = LogisticRegression(C=0.3, max_iter=1000).fit(Z_tr, y_cls)
    xgb_guard = XGBRegressor(
        objective="reg:absoluteerror", n_estimators=120, max_depth=3, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, reg_alpha=1.0,
        random_state=seed, verbosity=0, n_jobs=1
    ).fit(X_tr[:, hops_idx], y_stale)
    prec_yj = LedoitWolf().fit(Z_tr).precision_

    def opt_style_prob(X_in):
        Z_in = yj.transform(X_in)
        return 0.50 * lda.predict_proba(Z_in) + 0.50 * lr.predict_proba(Z_in)

    def guard_stale(X_in):
        return xgb_guard.predict(X_in[:, hops_idx])

    # --- B. INDEPENDENT FROZEN EVALUATOR (distinct model families; NEVER seen by optimizer!) ---
    et_eval = ExtraTreesClassifier(
        n_estimators=400, min_samples_leaf=1, max_features="sqrt", random_state=seed + 77, n_jobs=-1
    ).fit(X_tr, y_cls)
    rf_eval = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=1, max_features="sqrt", random_state=seed + 88, n_jobs=-1
    ).fit(X_tr, y_cls)
    rf_stale_eval = RandomForestRegressor(
        n_estimators=200, criterion="absolute_error", min_samples_leaf=2, max_features=0.5,
        random_state=seed + 99, n_jobs=-1
    ).fit(X_tr[:, hops_idx], y_stale)
    et_sens_eval = ExtraTreesRegressor(
        n_estimators=250, min_samples_leaf=2, max_features=0.5, random_state=seed + 111, n_jobs=-1
    ).fit(X_tr, Y_tr)

    def indep_style_prob(X_in):
        return 0.60 * et_eval.predict_proba(X_in) + 0.40 * rf_eval.predict_proba(X_in)

    def indep_stale(X_in):
        return rf_stale_eval.predict(X_in[:, hops_idx])

    def indep_sensory(X_in):
        return et_sens_eval.predict(X_in)

    # Target centroids & bounds strictly from D \ {s}
    p02_raw = np.quantile(X_tr, 0.02, axis=0)
    p98_raw = np.quantile(X_tr, 0.98, axis=0)
    tgt_info = {}
    for ts in TARGET_STYLES:
        t_id = int(le.transform([ts])[0])
        m_t = (styles_tr == ts)
        tgt_info[ts] = {
            "id": t_id,
            "med_raw": np.median(X_tr[m_t], axis=0),
            "mu_yj": Z_tr[m_t].mean(axis=0),
            "mu_sens": Y_tr[m_t].mean(axis=0),
            "copula_pool": fit_style_copula_samples(X_tr, styles_tr, ts, n_samples=400, seed=seed + t_id),
        }

    W_lr = lr.coef_
    W_lda = lda.coef_
    W_disc = (
        W_lr / (np.linalg.norm(W_lr, axis=1, keepdims=True) + 1e-8)
        + W_lda / (np.linalg.norm(W_lda, axis=1, keepdims=True) + 1e-8)
    )

    return {
        "imp": imp, "yj": yj, "lda": lda, "lr": lr, "W_disc": W_disc,
        "prec_yj": prec_yj, "p02": p02_raw, "p98": p98_raw, "tgt_info": tgt_info,
        "opt_style_prob": opt_style_prob, "guard_stale": guard_stale,
        "indep_style_prob": indep_style_prob, "indep_stale": indep_stale, "indep_sensory": indep_sensory,
    }


def apply_guard(x_cand, x0, edit_idx, hops_set, guard_fn, mode):
    """
    mode in {'none', 'uniform', 'selective_reset'}
    Algorithm 1 ('selective_reset'):
      1. Rank edited hop coordinates by leave-one-out proxy reduction.
      2. Damp each coordinate with positive reduction (alpha in {0.5, 0.25, 0.0}), stopping once <= tau.
      3. Explicit full reset: if still > tau, reset ALL edited hop coordinates to x0, restoring f(x0).
    """
    if mode == "none":
        return x_cand
    tau = float(guard_fn(x0[None, :])[0])
    st_cur = float(guard_fn(x_cand[None, :])[0])
    if st_cur <= tau + 1e-5:
        return x_cand
    ed_hops = [g for g in edit_idx if g in hops_set]
    if not ed_hops:
        return x_cand

    x_work = x_cand.copy()
    if mode == "uniform":
        for a_h in [0.5, 0.25, 0.0]:
            x_try = x_cand.copy()
            x_try[ed_hops] = x0[ed_hops] + a_h * (x_cand[ed_hops] - x0[ed_hops])
            st_try = float(guard_fn(x_try[None, :])[0])
            x_work = x_try
            if st_try <= tau + 1e-5:
                break
        return x_work

    # Proposed Algorithm 1: selective coordinate-wise damping + explicit full reset
    imps = []
    for g in ed_hops:
        xr = x_cand.copy()
        xr[g] = x0[g]
        imps.append((st_cur - float(guard_fn(xr[None, :])[0]), g))
    imps.sort(reverse=True)
    st_work = st_cur
    for red, g in imps:
        if st_work <= tau + 1e-5:
            break
        if red <= 0:
            continue
        for a_g in [0.5, 0.25, 0.0]:
            x_try = x_work.copy()
            x_try[g] = x0[g] + a_g * (x_cand[g] - x0[g])
            st_try = float(guard_fn(x_try[None, :])[0])
            if st_try < st_work:
                x_work, st_work = x_try, st_try
            if st_work <= tau + 1e-5:
                break
    # Explicit full reset (Line 6-8 of Algorithm 1) guaranteeing f_defect(x') <= f_defect(x0)
    if st_work > tau + 1e-5:
        x_work[ed_hops] = x0[ed_hops]
    return x_work


def optimize_smce_raw(x0, z0, s_id, t_info, ub, m, k_budget, hops_set):
    """Steps 1-3 of Algorithm 1: leverage support + bounded L-BFGS-B + exact chemical projection."""
    p = len(x0)
    t_id = t_info["id"]
    mu_zt = t_info["mu_yj"]
    med_rt = t_info["med_raw"]

    dir_vec = mu_zt - z0
    disc_diff = m["W_disc"][t_id] - m["W_disc"][s_id]
    leverage = np.abs(disc_diff * dir_vec) + 0.35 * np.abs(dir_vec)

    actionable_mask = np.ones(p, dtype=bool)
    for d_idx in ub:
        if med_rt[d_idx] >= x0[d_idx]:
            actionable_mask[d_idx] = False
    avail = np.where(actionable_mask)[0]
    edit_idx = avail if k_budget >= len(avail) else avail[np.argsort(leverage[avail])[::-1][:k_budget]]

    lb_raw = np.minimum(x0[edit_idx], m["p02"][edit_idx])
    ub_raw = np.maximum(x0[edit_idx], m["p98"][edit_idx])
    for loc_i, g_idx in enumerate(edit_idx):
        if g_idx in ub:
            ub_raw[loc_i] = min(ub_raw[loc_i], ub[g_idx])
    x_lo = x0.copy(); x_lo[edit_idx] = lb_raw
    x_hi = x0.copy(); x_hi[edit_idx] = ub_raw
    z_lo = m["yj"].transform(x_lo[None, :])[0, edit_idx]
    z_hi = m["yj"].transform(x_hi[None, :])[0, edit_idx]
    b_lo, b_hi = np.minimum(z_lo, z_hi), np.maximum(z_lo, z_hi)
    bounds = list(zip(b_lo, b_hi))
    z_init = np.clip(z0[edit_idx] + 0.7 * (mu_zt[edit_idx] - z0[edit_idx]), b_lo, b_hi)

    lda, lr, prec_yj = m["lda"], m["lr"], m["prec_yj"]

    def obj_fn(z_sub):
        z_full = z0.copy(); z_full[edit_idx] = z_sub
        zf2 = z_full[None, :]
        p_comb = max(0.5 * float(lda.predict_proba(zf2)[0, t_id]) + 0.5 * float(lr.predict_proba(zf2)[0, t_id]), 1e-6)
        dz_tgt = z_full - mu_zt
        loss_man = 0.003 * float(dz_tgt @ prec_yj @ dz_tgt) / p
        loss_prox = 0.03 * float(np.mean((z_sub - mu_zt[edit_idx]) ** 2)) + 0.015 * float(np.mean((z_sub - z0[edit_idx]) ** 2))
        return -np.log(p_comb) + loss_man + loss_prox

    res = minimize(obj_fn, z_init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
    z_opt = z0.copy(); z_opt[edit_idx] = res.x
    x_opt = m["yj"].inverse_transform(z_opt[None, :])[0]
    x_cand = x0.copy(); x_cand[edit_idx] = x_opt[edit_idx]
    for d_idx, u_val in ub.items():
        x_cand[d_idx] = min(x_cand[d_idx], u_val)

    # Also build same-k Sparse Prototype baseline (same edit_idx, same bounds, moved to target median)
    x_sp_proto = x0.copy()
    x_sp_proto[edit_idx] = np.clip(med_rt[edit_idx], lb_raw, ub_raw)
    for d_idx, u_val in ub.items():
        x_sp_proto[d_idx] = min(x_sp_proto[d_idx], u_val)

    return x_cand, x_sp_proto, edit_idx


def bootstrap_ci_over_sources(per_source_vals, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(per_source_vals, dtype=float)
    boots = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def run_benchmark():
    X_raw_nan, Y_sens, styles, beers, feat_225, sens_50, hops_idx, defect_idx, short_map, origin_map = load_all()
    le = LabelEncoder().fit(styles)
    src_indices = np.where(styles == "Pils/Lager")[0]
    hops_set = set(hops_idx)
    p = len(feat_225)

    # Define all methods to benchmark under strictly identical LOSO splits and independent evaluators
    method_keys = [
        "0. Unedited Source",
        "1. Dense Gaussian Copula (k=225)",
        "2. Dense Prototype Shift (k=225)",
    ]
    for k_b in [5, 10, 15, 25, 40]:
        method_keys.append(f"3. Sparse Prototype (k={k_b})")
        method_keys.append(f"4. SMCE No Guard (k={k_b})")
        method_keys.append(f"5. SMCE Uniform Guard (k={k_b})")
        method_keys.append(f"6. Proposed SMCE Alg. 1 (k={k_b})")

    # Store per-transfer records per method so we can aggregate BOTH overall AND per-source (11 sources)!
    records = {mk: [] for mk in method_keys}
    candidate_examples = {}

    for s_rank, s_i in enumerate(src_indices):
        tr_mask = np.ones(len(styles), dtype=bool)
        tr_mask[s_i] = False
        m = fit_loso_models(X_raw_nan[tr_mask], Y_sens[tr_mask], styles[tr_mask], hops_idx, sens_50, le, seed=42 + s_rank)

        x0 = m["imp"].transform(X_raw_nan[s_i : s_i + 1])[0]
        z0 = m["yj"].transform(x0[None, :])[0]
        s_id = int(le.transform([styles[s_i]])[0])
        ub = defect_upper_bounds(x0, defect_idx)

        st_guard_0 = float(m["guard_stale"](x0[None, :])[0])
        st_indep_0 = float(m["indep_stale"](x0[None, :])[0])
        sens_0 = m["indep_sensory"](x0[None, :])[0]

        def score_one(mk, ts, x_cf):
            t_info = m["tgt_info"][ts]
            t_id = t_info["id"]
            p_opt = m["opt_style_prob"](x_cf[None, :])[0]
            p_ind = m["indep_style_prob"](x_cf[None, :])[0]
            st_g = float(m["guard_stale"](x_cf[None, :])[0])
            st_i = float(m["indep_stale"](x_cf[None, :])[0])
            sens_1 = m["indep_sensory"](x_cf[None, :])[0]
            z_cf = m["yj"].transform(x_cf[None, :])[0]

            l0 = int(np.sum(np.abs(x_cf - x0) > 1e-6))
            l2_yj = float(np.linalg.norm(z_cf - z0))
            dz = z_cf - t_info["mu_yj"]
            mahal = float(np.sqrt(max(0.0, dz @ m["prec_yj"] @ dz)) / np.sqrt(p))
            viol = int(check_defect_violations(x_cf, ub))

            opt_top1 = int(int(np.argmax(p_opt)) == t_id)
            ind_top1 = int(int(np.argmax(p_ind)) == t_id)
            ind_top3 = int(t_id in np.argsort(p_ind)[::-1][:3])
            g_safe = int(st_g <= st_guard_0 + 1e-4)
            i_safe = int(st_i <= st_indep_0 + 1e-4)
            d_sens_0 = float(np.linalg.norm(sens_0 - t_info["mu_sens"]))
            d_sens_1 = float(np.linalg.norm(sens_1 - t_info["mu_sens"]))

            # Algorithm 1 post-reset acceptance (joint optimizer gate + guard proxy + 0 bounds + non-trivial edit)
            opt_joint = int(l0 > 0 and opt_top1 == 1 and g_safe == 1 and viol == 0)
            cand_ind_joint_top3 = int(ind_top3 == 1 and i_safe == 1 and viol == 0)
            cand_ind_joint_top1 = int(ind_top1 == 1 and i_safe == 1 and viol == 0)
            # Delivered system output: abstaining methods (SMCE Uniform / Alg. 1) count abstention as failed (0);
            # non-abstaining baselines always emit their candidate.
            has_abstain = ("Uniform Guard" in mk) or ("Alg. 1" in mk)
            emitted = opt_joint if has_abstain else 1
            deliv_ind_joint_top3 = int(emitted == 1 and cand_ind_joint_top3 == 1)
            deliv_ind_joint_top1 = int(emitted == 1 and cand_ind_joint_top1 == 1)

            records[mk].append({
                "source_idx": int(s_i), "beer": str(beers[s_i]), "target": ts,
                "l0": l0, "l2_yj": l2_yj, "mahal": mahal, "viol": viol,
                "opt_p_tgt": float(p_opt[t_id]), "ind_p_tgt": float(p_ind[t_id]),
                "opt_top1": opt_top1, "ind_top1": ind_top1, "ind_top3": ind_top3,
                "guard_noninc": g_safe, "indep_noninc": i_safe,
                "guard_delta": st_g - st_guard_0, "indep_delta": st_i - st_indep_0,
                "opt_joint_accept": opt_joint,
                "cand_indep_joint_top3": cand_ind_joint_top3, "cand_indep_joint_top1": cand_ind_joint_top1,
                "deliv_indep_joint_top3": deliv_ind_joint_top3, "deliv_indep_joint_top1": deliv_ind_joint_top1,
                "sens_dist": d_sens_1, "sens_dist_red": d_sens_0 - d_sens_1,
            })

        for ts in TARGET_STYLES:
            t_info = m["tgt_info"][ts]
            t_id = t_info["id"]

            # 0. Unedited
            score_one("0. Unedited Source", ts, x0.copy())

            # 1. Dense Gaussian Copula (k=225, screened using ONLY optimizer surrogate!)
            pool = t_info["copula_pool"].copy()
            for d_idx, u_val in ub.items():
                pool[:, d_idx] = np.minimum(pool[:, d_idx], u_val)
            p_pool = m["opt_style_prob"](pool)[:, t_id]
            st_pool = m["guard_stale"](pool)
            d_z = np.linalg.norm(m["yj"].transform(pool) - z0, axis=1)
            sc_cop = p_pool - 0.02 * d_z - 0.5 * np.maximum(0.0, st_pool - st_guard_0)
            score_one("1. Dense Gaussian Copula (k=225)", ts, pool[int(np.argmax(sc_cop))])

            # 2. Dense Prototype Shift (k=225)
            med_t = t_info["med_raw"]
            best_x, best_sc = x0.copy(), -1e9
            for lam in np.linspace(0.2, 1.0, 17):
                cand = (1.0 - lam) * x0 + lam * med_t
                for d_idx, u_val in ub.items():
                    cand[d_idx] = min(cand[d_idx], u_val)
                sc = float(m["opt_style_prob"](cand[None, :])[0, t_id]) - 0.25 * lam
                if sc > best_sc:
                    best_sc, best_x = sc, cand
            score_one("2. Dense Prototype Shift (k=225)", ts, best_x)

            # 3-6. Matched-Budget Sparse Methods & Guard Ablations
            for k_b in [5, 10, 15, 25, 40]:
                x_raw_opt, x_sp_proto, edit_idx = optimize_smce_raw(x0, z0, s_id, t_info, ub, m, k_b, hops_set)
                x_unif = apply_guard(x_raw_opt, x0, edit_idx, hops_set, m["guard_stale"], "uniform")
                x_sel = apply_guard(x_raw_opt, x0, edit_idx, hops_set, m["guard_stale"], "selective_reset")

                score_one(f"3. Sparse Prototype (k={k_b})", ts, x_sp_proto)
                score_one(f"4. SMCE No Guard (k={k_b})", ts, x_raw_opt)
                score_one(f"5. SMCE Uniform Guard (k={k_b})", ts, x_unif)
                score_one(f"6. Proposed SMCE Alg. 1 (k={k_b})", ts, x_sel)

                # Save held-out computational candidate example for Beer #124 -> Tripel & Hoppy at k=15
                if k_b == 15 and "124" in str(beers[s_i]) and ts in ("Tripel", "Hoppy"):
                    z_sel = m["yj"].transform(x_sel[None, :])[0]
                    dz_abs = np.abs(z_sel - z0)
                    top8 = np.argsort(dz_abs)[::-1][:8]
                    candidate_examples[ts] = {
                        "beer": str(beers[s_i]),
                        "target_style": ts,
                        "budget_k": 15,
                        "status": "Computational candidate (held-out source; pending physical/sensory verification)",
                        "opt_p_before": float(m["opt_style_prob"](x0[None, :])[0, t_id]),
                        "opt_p_after": float(m["opt_style_prob"](x_sel[None, :])[0, t_id]),
                        "indep_p_before": float(m["indep_style_prob"](x0[None, :])[0, t_id]),
                        "indep_p_after": float(m["indep_style_prob"](x_sel[None, :])[0, t_id]),
                        "indep_rank_after": int(1 + np.where(np.argsort(m["indep_style_prob"](x_sel[None, :])[0])[::-1] == t_id)[0][0]),
                        "guard_stale_before": st_guard_0,
                        "guard_stale_after": float(m["guard_stale"](x_sel[None, :])[0]),
                        "indep_stale_before": st_indep_0,
                        "indep_stale_after": float(m["indep_stale"](x_sel[None, :])[0]),
                        "top_edits": [
                            {
                                "compound": feat_225[idx],
                                "short_name": str(short_map.get(feat_225[idx], feat_225[idx])),
                                "origin": str(origin_map.get(feat_225[idx], "Unknown")),
                                "x0_input": float(x0[idx]),
                                "x_cf_input": float(x_sel[idx]),
                                "delta_input": float(x_sel[idx] - x0[idx]),
                                "delta_z_yj": float(z_sel[idx] - z0[idx]),
                            }
                            for idx in top8
                        ],
                    }
        print(f"  LOSO source {s_rank + 1}/{len(src_indices)} ({beers[s_i]}) done", flush=True)

    # Aggregate metrics per method (BOTH overall AND clustered across the 11 independent sources!)
    summary_rows = []
    source_ci_k15_k40 = {}
    for mk in method_keys:
        df_m = pd.DataFrame(records[mk])
        by_src = df_m.groupby("source_idx").mean(numeric_only=True)
        row = {
            "method": mk,
            "mean_L0_edited": float(df_m["l0"].mean()),
            "opt_top1_rate": float(df_m["opt_top1"].mean()),
            "opt_joint_accept_rate": float(df_m["opt_joint_accept"].mean()),
            "opt_abstain_rate": float(1.0 - df_m["opt_joint_accept"].mean()),
            "indep_top1_rate": float(df_m["ind_top1"].mean()),
            "indep_top1_src_sd": float(by_src["ind_top1"].std(ddof=1)),
            "indep_top3_rate": float(df_m["ind_top3"].mean()),
            "indep_top3_src_sd": float(by_src["ind_top3"].std(ddof=1)),
            "guard_stale_noninc": float(df_m["guard_noninc"].mean()),
            "indep_stale_noninc": float(df_m["indep_noninc"].mean()),
            "indep_stale_src_sd": float(by_src["indep_noninc"].std(ddof=1)),
            "hard_bound_violations": int(df_m["viol"].sum()),
            "cand_joint_indep_top1_safe": float(df_m["cand_indep_joint_top1"].mean()),
            "cand_joint_indep_top3_safe": float(df_m["cand_indep_joint_top3"].mean()),
            "deliv_joint_indep_top1_safe": float(df_m["deliv_indep_joint_top1"].mean()),
            "deliv_joint_indep_top3_safe": float(df_m["deliv_indep_joint_top3"].mean()),
            "deliv_joint_indep_top1_src_sd": float(by_src["deliv_indep_joint_top1"].std(ddof=1)),
            "deliv_joint_indep_top3_src_sd": float(by_src["deliv_indep_joint_top3"].std(ddof=1)),
            "joint_indep_top1_safe": float(df_m["deliv_indep_joint_top1"].mean()),
            "joint_indep_top3_safe": float(df_m["deliv_indep_joint_top3"].mean()),
            "mean_indep_p_tgt": float(df_m["ind_p_tgt"].mean()),
            "mean_sens_dist": float(df_m["sens_dist"].mean()),
            "mean_sens_dist_red": float(df_m["sens_dist_red"].mean()),
            "mean_norm_mahal": float(df_m["mahal"].mean()),
            "mean_edit_L2_yj": float(df_m["l2_yj"].mean()),
        }
        summary_rows.append(row)
        if any(tag in mk for tag in ["k=15)", "k=25)", "k=40)", "Copula", "Prototype Shift"]):
            source_ci_k15_k40[mk] = {
                "indep_top3_ci95": list(bootstrap_ci_over_sources(by_src["ind_top3"].values)),
                "indep_stale_noninc_ci95": list(bootstrap_ci_over_sources(by_src["indep_noninc"].values)),
                "deliv_joint_top1_ci95": list(bootstrap_ci_over_sources(by_src["deliv_indep_joint_top1"].values)),
                "deliv_joint_top3_ci95": list(bootstrap_ci_over_sources(by_src["deliv_indep_joint_top3"].values)),
                "cand_joint_top3_ci95": list(bootstrap_ci_over_sources(by_src["cand_indep_joint_top3"].values)),
                "opt_joint_accept_ci95": list(bootstrap_ci_over_sources(by_src["opt_joint_accept"].values)),
            }

    df_sum = pd.DataFrame(summary_rows)
    print("\n=== Experiment 5: Beer LOSO Counterfactual Recourse (11 Held-Out Sources x 4 Targets, Independent Evaluator) ===")
    cols_show = ["method", "mean_L0_edited", "opt_joint_accept_rate", "indep_top1_rate", "indep_top3_rate",
                 "guard_stale_noninc", "indep_stale_noninc", "cand_joint_indep_top1_safe", "deliv_joint_indep_top1_safe", "deliv_joint_indep_top3_safe"]
    print(df_sum[cols_show].to_string(index=False))

    df_sum.to_csv(os.path.join(RES_DIR, "exp5_counterfactual_pareto.csv"), index=False)
    with open(os.path.join(RES_DIR, "exp5_counterfactual_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "protocol": "Leave-One-Source-Out across 11 Pils/Lager source beers (249 training beers per source); "
                        "decoupled optimizer surrogate (LDA+LR, XGB-L1) vs independent frozen evaluator (ET+RF style, RF-L1 stale, ET sensory).",
            "pareto_table": summary_rows,
            "source_clustered_bootstrap_ci95": source_ci_k15_k40,
            "candidate_examples": candidate_examples,
        }, f, indent=2)
    print("\nSaved LOSO Exp 5 results cleanly.")


if __name__ == "__main__":
    run_benchmark()
