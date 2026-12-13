"""Experiment 10: empirical interval coverage on held-out styles and classes.

Outer tests leave one Beer style or DREAM chemical class out. Calibration
scores come from row-wise or group-wise inner out-of-fold predictions. The
outer model fits all outer training rows. These OOF transfer experiments
do not establish split-conformal guarantees for shifted test groups.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from exp7_ext_dream_olfaction import load_dream_raw, select_descriptors_infold
from leakfree_protocol import conformal_quantile

PROJECT_DIR = Path(__file__).resolve().parents[1]
RES_DIR = PROJECT_DIR / "results"
DROP_BEER = {
    "kcalperc", "esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum",
    "X3.methyl.2.butenal",
}
SCHEMES = {
    "row_oof": "Row-wise OOF",
    "mahal_row_oof": "Mahalanobis-scaled row-wise OOF",
    "weighted_row_oof": "Tempered density-ratio weighted row-wise OOF",
    "group_oof": "Group-wise OOF",
    "mahal_group_oof": "Mahalanobis-scaled group-wise OOF",
}


def make_prep():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("asinh", FunctionTransformer(np.arcsinh, validate=False)),
        ("sc", StandardScaler()),
    ])


def weighted_quantile(values, weights, q, test_weight):
    """Quantile with calibration masses on scores and test mass at infinity."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order], dtype=float)
    cutoff = q * (cumulative[-1] + test_weight)
    index = np.searchsorted(cumulative, cutoff, side="left")
    return float(values[order[index]]) if index < len(values) else np.inf


def fold_predictions(X, Y, tr, ev, core_idx):
    """Fit on tr and return predictions in the original response units."""
    if core_idx is not None:
        columns = select_descriptors_infold(X, core_idx, tr, target_p=250)
        X_tr, X_ev = X[np.ix_(tr, columns)], X[np.ix_(ev, columns)]
        mean = Y[tr].mean(axis=0)
        scale = np.maximum(Y[tr].std(axis=0), 1e-8)
        Y_tr = (Y[tr] - mean) / scale
    else:
        X_tr, X_ev, Y_tr = X[tr], X[ev], Y[tr]
        mean, scale = 0.0, 1.0

    prep = make_prep()
    X_tr_s, X_ev_s = prep.fit_transform(X_tr), prep.transform(X_ev)
    p_lin = Ridge(alpha=500.0).fit(X_tr_s, Y_tr).predict(X_ev_s)

    imp = SimpleImputer(strategy="median")
    X_tr_r, X_ev_r = imp.fit_transform(X_tr), imp.transform(X_ev)
    trees = ExtraTreesRegressor(
        n_estimators=180, min_samples_leaf=2, max_features=0.5,
        random_state=42, n_jobs=-1,
    )
    p_trees = trees.fit(X_tr_r, Y_tr).predict(X_ev_r)

    geometry = LedoitWolf().fit(X_tr_s)
    distances_tr = np.sqrt(geometry.mahalanobis(X_tr_s))
    distances_ev = np.sqrt(geometry.mahalanobis(X_ev_s))
    ratio = distances_ev / max(float(np.median(distances_tr)), 1e-6)
    return (0.40 * p_lin + 0.60 * p_trees) * scale + mean, ratio, X_tr_s, X_ev_s


def oof_residuals(X, Y, outer_train, splits, core_idx, comparison_scale):
    residuals = np.full_like(Y[outer_train], np.nan)
    studentizers = np.full(len(outer_train), np.nan)
    for inner_train, inner_cal in splits:
        train_rows = outer_train[inner_train]
        cal_rows = outer_train[inner_cal]
        prediction, ratio, _, _ = fold_predictions(X, Y, train_rows, cal_rows, core_idx)
        residuals[inner_cal] = np.abs(Y[cal_rows] - prediction) / comparison_scale
        studentizers[inner_cal] = 1.0 + 0.65 * np.maximum(0.0, ratio - 1.0)
    if not np.all(np.isfinite(residuals)) or not np.all(np.isfinite(studentizers)):
        raise ValueError("Every outer training row must have a finite inner OOF score")
    return residuals, studentizers


def density_weights(Z_tr, Z_te):
    """Tempered odds from a domain classifier fitted to unlabeled covariates."""
    domains = np.r_[np.zeros(len(Z_tr)), np.ones(len(Z_te))]
    features = np.vstack([Z_tr, Z_te])
    classifier = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500)
    p_domain = classifier.fit(features, domains).predict_proba(features)[:, 1]
    p_domain = np.clip(p_domain, 0.02, 0.98)
    weights = np.sqrt(p_domain / (1.0 - p_domain))
    return weights[:len(Z_tr)], weights[len(Z_tr):]


def scheme_radii(res_row, s_row, res_group, s_group, s_te, scale, w_tr, w_te, alpha):
    """Return marginal and simultaneous joint radii in common output units."""
    q = res_row.shape[1]
    n_test = len(s_te)
    radii = {}
    for method, scores, multipliers in (
        ("row_oof", res_row, np.ones(n_test)),
        ("mahal_row_oof", res_row / s_row[:, None], s_te),
        ("group_oof", res_group, np.ones(n_test)),
        ("mahal_group_oof", res_group / s_group[:, None], s_te),
    ):
        marginal = conformal_quantile(scores, alpha, axis=0) * multipliers[:, None]
        joint_scores = (scores / scale).max(axis=1)
        joint = conformal_quantile(joint_scores, alpha) * scale * multipliers[:, None]
        radii[method] = marginal, joint

    marginal = np.empty((n_test, q))
    joint = np.empty_like(marginal)
    joint_scores = (res_row / scale).max(axis=1)
    for i, weight in enumerate(w_te):
        marginal[i] = [
            weighted_quantile(scores, w_tr, 1.0 - alpha, weight)
            for scores in res_row.T
        ]
        joint[i] = weighted_quantile(joint_scores, w_tr, 1.0 - alpha, weight) * scale
    radii["weighted_row_oof"] = marginal, joint
    return radii


def finite_mean(values):
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def summarize_scheme(records, distant_groups):
    errors = np.concatenate([record[1] for record in records])
    marginal = np.concatenate([record[2] for record in records])
    joint = np.concatenate([record[3] for record in records])
    marginal_hit = errors <= marginal
    joint_hit = np.all(errors <= joint, axis=1)
    marginal_finite = np.isfinite(marginal)
    joint_finite = np.all(np.isfinite(joint), axis=1)
    group_coverage = {
        group: float((err <= rad).mean()) for group, err, rad, _ in records
    }
    return {
        "sample_cov": float(marginal_hit.mean()),
        "joint_cov": float(joint_hit.mean()),
        "macro_group_cov": float(np.mean(list(group_coverage.values()))),
        "distant_group_cov": float(np.mean([group_coverage[g] for g in distant_groups])),
        "distant_groups": "; ".join(distant_groups),
        "mean_width": float(np.mean(2.0 * marginal)),
        "mean_finite_marginal_width": finite_mean(2.0 * marginal),
        "marginal_unbounded_frac": float((~marginal_finite).mean()),
        "marginal_finite_cov": finite_mean(marginal_hit[marginal_finite]),
        "joint_unbounded_frac": float((~joint_finite).mean()),
        "joint_finite_cov": finite_mean(joint_hit[joint_finite]),
        "n_test_rows": len(errors),
        "n_targets": errors.shape[1],
    }


def run_group_shift_conformal(ds_name, X, Y, groups, core_idx=None):
    alphas = [0.10, 0.20]
    all_radii = {alpha: {method: [] for method in SCHEMES} for alpha in alphas}
    distances = {}
    absolute_errors = []
    per_group = []
    for tr, te in LeaveOneGroupOut().split(X, groups=groups):
        group = str(groups[te[0]])
        train_groups = groups[tr]
        row_splits = KFold(n_splits=4, shuffle=True, random_state=42).split(tr)
        group_kfold = GroupKFold(n_splits=min(5, len(np.unique(train_groups))))
        group_splits = group_kfold.split(tr, groups=train_groups)

        # Inner predictions are first restored to raw units. This outer training
        # scale then expresses all calibration and test residuals on the same axis.
        raw_sd = np.maximum(Y[tr].std(axis=0), 1e-8)
        comparison_scale = raw_sd if core_idx is not None else np.ones(Y.shape[1])
        joint_scale = raw_sd / comparison_scale
        prediction, ratio, Z_tr, Z_te = fold_predictions(X, Y, tr, te, core_idx)
        errors = np.abs(Y[te] - prediction) / comparison_scale
        res_row, s_row = oof_residuals(X, Y, tr, row_splits, core_idx, comparison_scale)
        res_group, s_group = oof_residuals(X, Y, tr, group_splits, core_idx, comparison_scale)
        s_te = 1.0 + 0.65 * np.maximum(0.0, ratio - 1.0)
        w_tr, w_te = density_weights(Z_tr, Z_te)

        distances[group] = float(ratio.mean())
        absolute_errors.append(errors)
        for alpha in alphas:
            result = scheme_radii(res_row, s_row, res_group, s_group, s_te, joint_scale, w_tr, w_te, alpha)
            for method, (marginal, joint) in result.items():
                all_radii[alpha][method].append((group, errors, marginal, joint))
                per_group.append({
                    "dataset": ds_name,
                    "group": group,
                    "n_group": len(te),
                    "mean_mahal_ratio": distances[group],
                    "nominal": f"{1.0-alpha:.0%}",
                    "scheme_id": method,
                    "marginal_cov": float((errors <= marginal).mean()),
                    "joint_cov": float(np.all(errors <= joint, axis=1).mean()),
                    "marginal_unbounded_frac": float(np.isinf(marginal).mean()),
                    "joint_unbounded_frac": float(np.isinf(joint).any(axis=1).mean()),
                    "max_test_mass": float(np.max(w_te / (w_tr.sum() + w_te))),
                })
        print(f"[{ds_name}] {group}: {len(te)} test rows", flush=True)

    # The same label-free distance ranking is used for every method and level.
    n_distant = max(1, len(distances) // 4)
    distant_groups = sorted(distances, key=lambda group: (-distances[group], group))[:n_distant]
    for row in per_group:
        row["in_distant_subset"] = row["group"] in distant_groups

    summary = []
    for alpha, methods in all_radii.items():
        for method, records in methods.items():
            summary.append({
                "dataset": ds_name,
                "nominal": f"{1.0-alpha:.0%}",
                "scheme_id": method,
                "scheme": SCHEMES[method],
                **summarize_scheme(records, distant_groups),
            })
    meta = {
        "dataset": ds_name,
        "mae": float(np.concatenate(absolute_errors).mean()),
        "mae_units": "outer-training target standard deviations" if core_idx is not None else "Beer dataset response units",
        "n_groups": len(distances),
        "distant_groups": distant_groups,
        "mean_mahal_ratio_by_group": distances,
    }
    return summary, per_group, meta


def load_beer_and_dream():
    raw_dir = PROJECT_DIR / "data" / "raw"
    beer_features = pd.read_csv(raw_dir / "1.csv")
    beer_targets = pd.read_csv(raw_dir / "4.csv")
    meta = {"beer", "beer_id", "tasting_category_fine"}
    X_beer = beer_features.drop(columns=list(meta | DROP_BEER)).to_numpy(dtype=float)
    Y_beer = beer_targets.drop(columns=list(meta)).to_numpy(dtype=float)
    beer_groups = beer_features["tasting_category_fine"].to_numpy()
    X_dream, _, core_idx, Y_dream, dream_groups, _ = load_dream_raw()
    return (X_beer, Y_beer, beer_groups), (X_dream, Y_dream, dream_groups, core_idx)


def main():
    beer, dream = load_beer_and_dream()
    beer_summary, beer_groups, beer_metadata = run_group_shift_conformal("Belgian Beer LOGO (22 unseen styles)", *beer)
    dream_summary, dream_groups, dream_metadata = run_group_shift_conformal("DREAM Olfaction LOCO (6 unseen classes)", *dream)
    summary = beer_summary + dream_summary
    groups = beer_groups + dream_groups
    RES_DIR.mkdir(parents=True, exist_ok=True)

    table = pd.DataFrame(summary)
    print("\n=== Experiment 10: empirical held-out-group interval coverage ===")
    print(table.to_string(index=False))
    table.to_csv(RES_DIR / "exp10_logo_weighted_conformal.csv", index=False)
    pd.DataFrame(groups).to_csv(RES_DIR / "exp10_per_group_conformal.csv", index=False)
    # Preserve infinity without relying on the non-standard JSON Infinity token.
    json_summary = [
        {**row, "mean_width": "Infinity" if np.isinf(row["mean_width"]) else row["mean_width"]}
        for row in summary
    ]
    with (RES_DIR / "exp10_logo_conformal_summary.json").open("w", encoding="utf-8") as stream:
        json.dump({
            "summary": json_summary,
            "per_group": groups,
            "datasets": [beer_metadata, dream_metadata],
        }, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
