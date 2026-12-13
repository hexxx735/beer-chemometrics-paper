"""
Shared leak-free evaluation protocol (used by all prediction / calibration experiments)
=====================================================================================
For every OUTER fold (tr, te), labels of te are never used for fitting anything. Inside tr:

    tr = prop U cal          (cal = random 20% of tr, held out from every fitted object)

1. In-fold graphs: feature graph L_X and target graph L_Y are built from Spearman correlations of
   the CURRENT training matrix only (columns aligned by name; never by matrix position).
2. Inner OOF bank on prop (K-fold): inner out-of-fold predictions P_in[prop] are used to learn
   ordinal cut-points and adaptive stacking weights. Nothing here touches cal or te.
3. Split conformal (Vovk et al., 2005; Lei et al., 2018): the predictor mu_prop (models fitted on
   prop, combined with weights learned on prop) predicts cal and te. Because mu_prop is independent
   of the exchangeable (cal, te) points,
       P{ |Y_j - mu_prop(X)_j| <= q_j } >= 1 - alpha       for every target j  (marginal)
   and with the max-standardized score s_i = max_j |r_ij| / sigma_j,
       P{ |Y_j - mu_prop(X)_j| <= q * sigma_j for all j } >= 1 - alpha   (joint, simultaneous).
4. Point predictions (MAE, Spearman, ordinal grades) use models refitted on the full tr.
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold


# ----------------------------------------------------------------------------- graphs
def spearman_matrix(M):
    """Spearman correlation of the columns of M (NaN-safe via column-median imputation)."""
    M = np.asarray(M, dtype=float).copy()
    if np.isnan(M).any():
        med = np.nanmedian(M, axis=0)
        idx = np.where(np.isnan(M))
        M[idx] = np.take(med, idx[1])
    R = spearmanr(M)[0]
    return np.atleast_2d(np.nan_to_num(R, nan=0.0))


def normalized_laplacian(R, thr):
    """Normalized Laplacian of the positive-correlation graph A_ij = R_ij * 1[R_ij >= thr]."""
    R = np.array(R, dtype=float, copy=True)
    np.fill_diagonal(R, 0.0)
    A = np.where(R >= thr, R, 0.0)
    d = A.sum(axis=1)
    inv = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    L = np.eye(len(R)) - inv[:, None] * A * inv[None, :]
    iso = d == 0
    L[iso, iso] = 0.0
    return L


def infold_laplacians(X_tr, Y_tr, thr_x=0.5, thr_y=0.35):
    return (normalized_laplacian(spearman_matrix(X_tr), thr_x),
            normalized_laplacian(spearman_matrix(Y_tr), thr_y))


# ----------------------------------------------------------------------------- conformal
def conformal_level(n_cal, alpha):
    return min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)


def conformal_quantile(scores, alpha, axis=0):
    """Exact split-conformal quantile: the k-th smallest score, k = ceil((n+1)(1-alpha)).
    Returns +inf if k > n. Guarantees P(score_test <= q) >= 1 - alpha under exchangeability."""
    s = np.sort(np.asarray(scores, dtype=float), axis=axis)
    n = s.shape[axis]
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        shape = list(s.shape); del shape[axis]
        return np.full(shape, np.inf) if shape else np.inf
    return np.take(s, k - 1, axis=axis)


def split_conformal_radius(cal_true, cal_pred, alpha):
    res = np.abs(np.atleast_2d(cal_true) - np.atleast_2d(cal_pred))
    return conformal_quantile(res, alpha, axis=0)


def split_conformal_joint_radius(cal_true, cal_pred, scale, alpha):
    res = np.abs(np.atleast_2d(cal_true) - np.atleast_2d(cal_pred)) / scale[None, :]
    return conformal_quantile(res.max(axis=1), alpha) * scale


# ----------------------------------------------------------------------------- outer bank
def _as2d(P, n):
    P = np.asarray(P, dtype=float)
    if P.ndim == 1:
        P = P[:, None]
    if P.shape[0] != n:
        P = P.T
    return P


def outer_fold_bank(fold_fn, tr, te, cal_frac=0.20, n_inner=4, seed=0, need_inner=True, groups=None):
    """
    fold_fn(train_idx, eval_idx) -> (len(eval_idx), q) predictions, fitting ONLY on train_idx.
    Returns:
      P_te   : predictions at te from the model fitted on all of tr  (point metrics)
      prop, cal : disjoint index arrays partitioning tr
      P_cal, P_te_prop : predictions of the prop-fitted model at cal and te (split conformal)
      P_in   : inner K-fold OOF predictions on prop (cut-points, stacking weights)
    When groups are supplied, they also define the calibration and inner OOF split units.
    """
    if groups is None:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(tr))
        n_cal = max(int(round(cal_frac * len(tr))), 10)
        cal, prop = tr[np.sort(perm[:n_cal])], tr[np.sort(perm[n_cal:])]
    else:
        groups = np.asarray(groups)
        if np.intersect1d(groups[tr], groups[te]).size:
            raise ValueError("Outer training and test partitions share a group")
        splitter = GroupShuffleSplit(n_splits=1, test_size=cal_frac, random_state=seed)
        prop_pos, cal_pos = next(splitter.split(tr, groups=groups[tr]))
        prop, cal = tr[prop_pos], tr[cal_pos]
        n_cal = len(cal)
        if np.intersect1d(groups[prop], groups[cal]).size:
            raise ValueError("Proper training and calibration partitions share a group")
    P_te = _as2d(fold_fn(tr, te), len(te))
    ev = np.concatenate([cal, te])
    P_ev = _as2d(fold_fn(prop, ev), len(ev))
    out = {"P_te": P_te, "prop": prop, "cal": cal, "P_cal": P_ev[:n_cal], "P_te_prop": P_ev[n_cal:]}
    if need_inner:
        P_in = np.zeros((len(prop), P_te.shape[1]))
        if groups is None:
            inner_splits = KFold(n_splits=n_inner, shuffle=True, random_state=seed).split(prop)
        else:
            inner_splits = GroupKFold(n_splits=n_inner).split(prop, groups=groups[prop])
        for itr, ite in inner_splits:
            if groups is not None and np.intersect1d(groups[prop[itr]], groups[prop[ite]]).size:
                raise ValueError("Inner training and validation partitions share a group")
            P_in[ite] = _as2d(fold_fn(prop[itr], prop[ite]), len(ite))
        out["P_in"] = P_in
    return out


def combine_banks(banks, weights):
    """Linear combination of banks from different models (same outer fold)."""
    keys = ["P_te", "P_cal", "P_te_prop", "P_in"]
    out = {k: banks[0][k] for k in ["prop", "cal"]}
    for k in keys:
        if all(k in b for b in banks):
            out[k] = sum(w * b[k] for w, b in zip(weights, banks))
    return out


def conformal_metrics(Y, te, bank, alpha=0.10):
    Y2 = Y if Y.ndim == 2 else Y[:, None]
    cal, prop = bank["cal"], bank["prop"]
    y_te, mu_te = Y2[te], bank["P_te_prop"]
    rad = split_conformal_radius(Y2[cal], bank["P_cal"], alpha)
    cov_marg = np.abs(y_te - mu_te) <= rad[None, :]
    scale = np.maximum(Y2[prop].std(axis=0), 1e-8)
    rad_j = split_conformal_joint_radius(Y2[cal], bank["P_cal"], scale, alpha)
    cov_joint = np.all(np.abs(y_te - mu_te) <= rad_j[None, :], axis=1)
    return {
        "cov_marginal": float(cov_marg.mean()),
        "width_marginal": float(np.mean(2.0 * rad)),
        "cov_per_target": cov_marg.mean(axis=0),
        "cov_joint": float(cov_joint.mean()),
        "width_joint": float(np.mean(2.0 * rad_j)),
        "n_cal": int(len(cal)),
    }


def upper_conformal_metrics(y, te, bank, alpha=0.10):
    """One-sided split-conformal upper bound U(x) = mu_prop(x) + q, residual r = y - mu."""
    y1 = np.ravel(y)
    r_cal = y1[bank["cal"]] - np.ravel(bank["P_cal"])
    qv = conformal_quantile(r_cal, alpha)
    cov = y1[te] <= np.ravel(bank["P_te_prop"]) + qv
    return {"cov_upper": float(cov.mean()), "margin_upper": float(qv)}


def simplex_weights(P_list, y, n_grid=21):
    """Non-negative weights summing to one minimizing macro MAE (exhaustive grid, 2-3 models)."""
    grid = np.linspace(0, 1, n_grid)
    m = len(P_list)
    if m == 2:
        cands = [(a, 1 - a) for a in grid]
    elif m == 3:
        cands = [(a, b, 1 - a - b) for a in grid for b in grid if a + b <= 1 + 1e-9]
    else:
        raise ValueError("simplex_weights supports 2 or 3 models")
    best_w, best = None, np.inf
    for w in cands:
        v = float(np.mean(np.abs(y - sum(wi * Pi for wi, Pi in zip(w, P_list)))))
        if v < best - 1e-12:
            best, best_w = v, np.array(w)
    return best_w


def nadeau_bengio_t(a, b, n_tr, n_te):
    from scipy.stats import t as t_dist
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    se = np.sqrt((1.0 / k + n_te / n_tr) * np.var(d, ddof=1))
    t_val = float(np.mean(d) / se) if se > 0 else 0.0
    return t_val, float(2.0 * (1.0 - t_dist.cdf(abs(t_val), df=k - 1)))
