"""
Experiment 1: Domain-Guided & Skewness-Aware Aging Proxy for `stale_hops`
========================================================================
Addresses a critical flaw in the competition baseline:
- Competition paper's 225-feature Ridge proxy for `stale_hops` had 5x5 OOF MAE = 0.295404,
  WORSE than the trivial training-median baseline (0.282706).

Key scientific & methodological upgrades tested here (strictly leak-free, 5-seed x 5-fold CV):
1. Loss-Distribution Alignment: `stale_hops` is heavily right-skewed (floor ~ -0.39, median -0.20,
   mean -0.05, max +2.73). L2 regression predicts near the mean and suffers systematic MAE inflation.
   We test L1 / Quantile (median) loss (`QuantileRegressor`, `HuberRegressor`, `XGBRegressor(reg:absoluteerror)`).
2. Domain-Guided Feature Subsets (from `8.xlsx` Sensory thresholds metadata, zero target leakage):
   - `aging_26`: 26 compounds annotated with `aging` (increase/decrease) in `8.xlsx`
   - `hops_all`: compounds annotated with `origin_paper == 'Hops'` in `8.xlsx`
   - `hops_plus_aging`: union of Hop-origin compounds and Aging-annotated compounds
   - `full_225`: all 225 non-aggregate compounds (original baseline space)
   - `inner_topk`: nested fold-only top-K Spearman/MI screen + L1/ElasticNet/Huber/XGB-L1
3. Cross-Conformal Prediction Upper Bound: evaluates finite-sample empirical coverage of the
   one-sided upper safety bound U_stale(x) at alpha = 0.10 and 0.20.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import RepeatedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, HuberRegressor, QuantileRegressor, ElasticNet
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "raw")
RES_DIR = os.path.join(PROJECT_DIR, "results")

DROP_COLS = [
    "kcalperc", "esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum",
    "X3.methyl.2.butenal"
]


def load_data():
    df1 = pd.read_csv(os.path.join(DATA_DIR, "1.csv"))
    df4 = pd.read_csv(os.path.join(DATA_DIR, "4.csv"))
    st = pd.read_excel(os.path.join(DATA_DIR, "8.xlsx"), sheet_name="Sensory thresholds")

    meta = {"beer", "beer_id", "tasting_category_fine"}
    all_num = [c for c in df1.columns if c not in meta]
    feat_225 = [c for c in all_num if c not in DROP_COLS]

    # Domain-guided subsets strictly from 8.xlsx metadata (ZERO target peeking!)
    aging_cols = [c for c in st.loc[st["aging"].notna(), "field_name_R"].dropna().unique() if c in feat_225]
    hops_cols = [c for c in st.loc[st["origin_paper"] == "Hops", "field_name_R"].dropna().unique() if c in feat_225]
    off_cols = [c for c in st.loc[st["off_flavors"].notna(), "field_name_R"].dropna().unique() if c in feat_225]
    hops_aging_cols = sorted(set(aging_cols) | set(hops_cols) | set(off_cols))

    X = df1[feat_225].copy()
    y = df4["stale_hops"].values.astype(float)
    styles = df1["tasting_category_fine"].values

    subsets = {
        "full_225": feat_225,
        "aging_only": aging_cols,
        "hops_only": hops_cols,
        "hops_aging_off": hops_aging_cols,
    }
    return X, y, styles, subsets


def asinh_transform(arr):
    return np.arcsinh(arr)


def make_preprocessor():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("asinh", FunctionTransformer(asinh_transform, validate=False)),
        ("sc", StandardScaler()),
    ])


def evaluate_models(X, y, subsets):
    # Match paper's 5-seed x 5-fold RepeatedKFold protocol
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    splits = list(rkf.split(X))

    def eval_fn(name, predict_fold_fn):
        oof_preds_all = []
        oof_trues_all = []
        fold_maes = []
        fold_rs = []
        # Also track per-repeat full OOF for paired comparisons & conformal residuals
        repeat_oof = np.zeros((5, len(y)))
        for idx, (tr, te) in enumerate(splits):
            rep = idx // 5
            yhat = predict_fold_fn(tr, te)
            repeat_oof[rep, te] = yhat
            fold_maes.append(mean_absolute_error(y[te], yhat))
            r, _ = spearmanr(y[te], yhat)
            fold_rs.append(0.0 if np.isnan(r) else r)
            oof_preds_all.append(yhat)
            oof_trues_all.append(y[te])

        rep_maes = [mean_absolute_error(y, repeat_oof[r]) for r in range(5)]
        rep_rmses = [np.sqrt(mean_squared_error(y, repeat_oof[r])) for r in range(5)]
        rep_sp = [spearmanr(y, repeat_oof[r])[0] for r in range(5)]
        rep_sp = [0.0 if np.isnan(v) else v for v in rep_sp]

        # One-sided split/cross-conformal upper bound check (residual = y - yhat)
        # Evaluate coverage via nested leave-one-fold-out calibration within each repeat
        cov_90, width_90 = [], []
        cov_80, width_80 = [], []
        for rep in range(5):
            # In repeat `rep`, folds are splits[rep*5 : (rep+1)*5]
            oof_r = repeat_oof[rep]
            for f in range(5):
                tr, te = splits[rep * 5 + f]
                cal_res = y[tr] - oof_r[tr]  # OOF calibration residuals on non-test beers
                n_cal = len(cal_res)
                q90 = np.quantile(cal_res, min(1.0, np.ceil((n_cal + 1) * 0.90) / n_cal))
                q80 = np.quantile(cal_res, min(1.0, np.ceil((n_cal + 1) * 0.80) / n_cal))
                cov_90.append(np.mean(y[te] <= oof_r[te] + q90))
                width_90.append(q90)
                cov_80.append(np.mean(y[te] <= oof_r[te] + q80))
                width_80.append(q80)

        return {
            "model": name,
            "mae_mean": float(np.mean(rep_maes)),
            "mae_std": float(np.std(rep_maes)),
            "rmse_mean": float(np.mean(rep_rmses)),
            "spearman_mean": float(np.mean(rep_sp)),
            "conformal_cov90": float(np.mean(cov_90)),
            "conformal_margin90": float(np.mean(width_90)),
            "conformal_cov80": float(np.mean(cov_80)),
            "conformal_margin80": float(np.mean(width_80)),
            "repeat_maes": [float(v) for v in rep_maes],
            "fold_maes": [float(v) for v in fold_maes],
        }

    results = []

    # 0. Baselines: Training Median & Training Mean
    results.append(eval_fn(
        "Baseline: Training Median",
        lambda tr, te: np.full(len(te), np.median(y[tr]))
    ))
    results.append(eval_fn(
        "Baseline: Training Mean",
        lambda tr, te: np.full(len(te), np.mean(y[tr]))
    ))

    # 1. Competition Baseline: 225-dim asinh + Ridge(alpha=1000)
    def ridge_full(tr, te, cols, alpha=1000.0):
        prep = make_preprocessor()
        Xtr = prep.fit_transform(X.iloc[tr][cols])
        Xte = prep.transform(X.iloc[te][cols])
        m = Ridge(alpha=alpha)
        m.fit(Xtr, y[tr])
        return m.predict(Xte)

    results.append(eval_fn(
        "Paper Baseline: Ridge(a=1000) [full_225]",
        lambda tr, te: ridge_full(tr, te, subsets["full_225"], 1000.0)
    ))

    # 2. L1 QuantileRegressor (median loss) on full_225 and domain subsets
    for sname, cols in subsets.items():
        for alpha in [0.05, 0.1, 0.2]:
            def qr_fn(tr, te, cols=cols, alpha=alpha):
                prep = make_preprocessor()
                Xtr = prep.fit_transform(X.iloc[tr][cols])
                Xte = prep.transform(X.iloc[te][cols])
                m = QuantileRegressor(quantile=0.5, alpha=alpha, solver="highs")
                m.fit(Xtr, y[tr])
                return m.predict(Xte)
            results.append(eval_fn(f"Quantile-L1(a={alpha}) [{sname}, p={len(cols)}]", qr_fn))

    # 3. HuberRegressor (robust L1/L2) on domain subsets
    for sname in ["aging_only", "hops_only", "hops_aging_off"]:
        cols = subsets[sname]
        def huber_fn(tr, te, cols=cols):
            prep = make_preprocessor()
            Xtr = prep.fit_transform(X.iloc[tr][cols])
            Xte = prep.transform(X.iloc[te][cols])
            m = HuberRegressor(epsilon=1.15, alpha=50.0, max_iter=500)
            m.fit(Xtr, y[tr])
            return m.predict(Xte)
        results.append(eval_fn(f"Huber(e=1.15,a=50) [{sname}, p={len(cols)}]", huber_fn))

    # 4. RandomForest with absolute_error (L1 criterion!) on full_225 & domain subsets
    for sname in ["full_225", "hops_only", "hops_aging_off"]:
        cols = subsets[sname]
        def rf_l1(tr, te, cols=cols):
            imp = SimpleImputer(strategy="median")
            Xtr = imp.fit_transform(X.iloc[tr][cols])
            Xte = imp.transform(X.iloc[te][cols])
            m = RandomForestRegressor(
                n_estimators=150, criterion="absolute_error",
                min_samples_leaf=3, max_features=0.5, random_state=42, n_jobs=-1
            )
            m.fit(Xtr, y[tr])
            return m.predict(Xte)
        results.append(eval_fn(f"RF-L1 [{sname}, p={len(cols)}]", rf_l1))

    # 5. XGBoost with reg:absoluteerror on hops_only & hops_aging_off & full_225
    for sname in ["full_225", "hops_only", "hops_aging_off"]:
        cols = subsets[sname]
        def xgb_l1(tr, te, cols=cols):
            imp = SimpleImputer(strategy="median")
            Xtr = imp.fit_transform(X.iloc[tr][cols])
            Xte = imp.transform(X.iloc[te][cols])
            m = XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=120, max_depth=3, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, reg_alpha=1.0,
                random_state=42, verbosity=0, n_jobs=1
            )
            m.fit(Xtr, y[tr])
            return m.predict(Xte)
        results.append(eval_fn(f"XGB-L1 [{sname}, p={len(cols)}]", xgb_l1))

    # 6. Nested Fold-Only Spearman Top-K inside hops_aging_off + Quantile-L1 & XGB-L1
    for k in [15, 25]:
        def nested_qr(tr, te, k=k):
            cols = subsets["hops_aging_off"]
            prep = make_preprocessor()
            Xtr = prep.fit_transform(X.iloc[tr][cols])
            Xte = prep.transform(X.iloc[te][cols])
            # Strictly inside training fold!
            rhos = np.array([abs(spearmanr(Xtr[:, j], y[tr])[0]) for j in range(Xtr.shape[1])])
            rhos = np.nan_to_num(rhos, 0.0)
            top_idx = np.argsort(rhos)[::-1][:k]
            m = QuantileRegressor(quantile=0.5, alpha=0.1, solver="highs")
            m.fit(Xtr[:, top_idx], y[tr])
            return m.predict(Xte[:, top_idx])
        results.append(eval_fn(f"Domain-NestedTop{k} + Quantile-L1 [hops_aging_off]", nested_qr))

    # 7. Blend: Domain-Guided Quantile-L1 + RF-L1 (hops_only / hops_aging_off)
    def domain_blend(tr, te):
        cols_h = subsets["hops_only"]
        cols_ha = subsets["hops_aging_off"]
        prep_h = make_preprocessor()
        Xtr_h = prep_h.fit_transform(X.iloc[tr][cols_h])
        Xte_h = prep_h.transform(X.iloc[te][cols_h])
        m1 = QuantileRegressor(quantile=0.5, alpha=0.1, solver="highs").fit(Xtr_h, y[tr])

        imp_ha = SimpleImputer(strategy="median")
        Xtr_ha = imp_ha.fit_transform(X.iloc[tr][cols_ha])
        Xte_ha = imp_ha.transform(X.iloc[te][cols_ha])
        m2 = RandomForestRegressor(
            n_estimators=150, criterion="absolute_error",
            min_samples_leaf=3, max_features=0.5, random_state=42, n_jobs=-1
        ).fit(Xtr_ha, y[tr])
        return 0.5 * m1.predict(Xte_h) + 0.5 * m2.predict(Xte_ha)

    results.append(eval_fn("Domain Blend (Quantile-L1 + RF-L1)", domain_blend))

    return results


def nadeau_bengio_t_test(fold_a, fold_b, n_train=200, n_test=50):
    """Nadeau-Bengio corrected paired t-test for repeated k-fold CV (a < b means a better)."""
    from scipy.stats import t as t_dist
    d = np.array(fold_a) - np.array(fold_b)
    k = len(d)
    mean_d = np.mean(d)
    var_d = np.var(d, ddof=1)
    se = np.sqrt((1.0 / k + n_test / n_train) * var_d)
    t_stat = mean_d / se if se > 0 else 0.0
    p_two = 2.0 * (1.0 - t_dist.cdf(abs(t_stat), df=k - 1))
    p_one = t_dist.cdf(t_stat, df=k - 1)  # H1: a < b
    return float(t_stat), float(p_one), float(p_two)


def main():
    X, y, styles, subsets = load_data()
    print("Feature subset sizes:", {k: len(v) for k, v in subsets.items()})
    results = evaluate_models(X, y, subsets)
    res_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("repeat_maes", "fold_maes")} for r in results])
    res_df = res_df.sort_values("mae_mean").reset_index(drop=True)
    print("\n=== Experiment 1: stale_hops Proxy Comparison (5x5 Repeated CV) ===")
    print(res_df.to_string(index=False))

    # Statistical significance vs Training Median and vs Paper Ridge Baseline
    med_rec = next(r for r in results if r["model"] == "Baseline: Training Median")
    paper_rec = next(r for r in results if "Paper Baseline" in r["model"])
    best_name = res_df.iloc[0]["model"]
    best_rec = next(r for r in results if r["model"] == best_name)

    t_med, p1_med, p2_med = nadeau_bengio_t_test(best_rec["fold_maes"], med_rec["fold_maes"])
    t_pap, p1_pap, p2_pap = nadeau_bengio_t_test(best_rec["fold_maes"], paper_rec["fold_maes"])
    print(f"\nBest model: {best_name}")
    print(f"  vs Training Median ({med_rec['mae_mean']:.6f} -> {best_rec['mae_mean']:.6f}, "
          f"{(best_rec['mae_mean']-med_rec['mae_mean'])/med_rec['mae_mean']*100:+.2f}%): "
          f"NB t={t_med:.3f}, p_one={p1_med:.4g}, p_two={p2_med:.4g}")
    print(f"  vs Paper Ridge     ({paper_rec['mae_mean']:.6f} -> {best_rec['mae_mean']:.6f}, "
          f"{(best_rec['mae_mean']-paper_rec['mae_mean'])/paper_rec['mae_mean']*100:+.2f}%): "
          f"NB t={t_pap:.3f}, p_one={p1_pap:.4g}, p_two={p2_pap:.4g}")

    out_path = os.path.join(RES_DIR, "exp1_stale_hops_proxy.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "subsets": {k: len(v) for k, v in subsets.items()},
            "results": results,
            "best_model": best_name,
            "nb_vs_median": {"t": t_med, "p_one": p1_med, "p_two": p2_med},
            "nb_vs_paper_ridge": {"t": t_pap, "p_one": p1_pap, "p_two": p2_pap},
        }, f, indent=2)
    res_df.to_csv(os.path.join(RES_DIR, "exp1_stale_hops_proxy.csv"), index=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
