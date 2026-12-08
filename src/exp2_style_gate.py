"""
Experiment 2: Calibrated Multi-Class Style Gate & Exact Split-Conformal LAC Sets
================================================================================
Belgian Beer 22-style classification (5 repeats x 3-fold stratified CV).

Leak-free protocol:
- Co-expression clusters (|rho| >= 0.70, size >= 2) are rebuilt INSIDE every training fold
  directly from X[train] Spearman correlations (never from full-data 2.csv).
- LAC conformal prediction sets (Sadinle et al., 2019) use exact Split Conformal inside each
  outer training fold: hold out a random 20% subset `cal` of `tr`, fit the classifier on
  `prop = tr minus cal`, compute non-conformity scores 1 - p(y_i | x_i) on `cal`, and evaluate
  coverage and average set size on `te`. Under exchangeability of (cal U {te}), this yields
  the exact finite-sample marginal guarantee P(Y_te in C(X_te)) >= 1 - alpha.
- Point metrics (Top-1, Top-3, Macro-F1, Super-5, Log-loss, ECE) use full-`tr` refitted models.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer, PowerTransformer, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, top_k_accuracy_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakfree_protocol import spearman_matrix, conformal_quantile

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "raw")
RES_DIR = os.path.join(PROJECT_DIR, "results")

DROP_COLS = [
    "kcalperc", "esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum",
    "X3.methyl.2.butenal"
]

SUPER_STYLE_MAP = {
    "Lambic": "Sour_Wild",
    "Kriek": "Sour_Wild",
    "Faro": "Sour_Wild",
    "Flanders old brown": "Sour_Wild",
    "West Flanders ale": "Sour_Wild",
    "Brett/cofermented": "Sour_Wild",
    "Blond": "Pale_Strong_Belgian",
    "Tripel": "Pale_Strong_Belgian",
    "Strong ale": "Pale_Strong_Belgian",
    "Saison": "Pale_Strong_Belgian",
    "Brut": "Pale_Strong_Belgian",
    "Amber": "Dark_Malty_Ale",
    "Brown": "Dark_Malty_Ale",
    "Dubbel": "Dark_Malty_Ale",
    "Christmas": "Dark_Malty_Ale",
    "Scotch": "Dark_Malty_Ale",
    "Stout/Porter": "Dark_Malty_Ale",
    "Pils/Lager": "Crisp_Hoppy_Wheat",
    "Hoppy": "Crisp_Hoppy_Wheat",
    "Wheat": "Crisp_Hoppy_Wheat",
    "Fruitbeer": "Fruit_LowAlc",
    "Low/No alcohol": "Fruit_LowAlc",
}


def load_data():
    df1 = pd.read_csv(os.path.join(DATA_DIR, "1.csv"))
    meta = {"beer", "beer_id", "tasting_category_fine"}
    feat_225 = [c for c in df1.columns if c not in meta and c not in DROP_COLS]
    X = df1[feat_225].values.astype(float)
    styles = df1["tasting_category_fine"].values
    super_styles = np.array([SUPER_STYLE_MAP[s] for s in styles])
    return X, styles, super_styles, feat_225


def build_infold_clusters(X_tr, thr=0.70):
    R = spearman_matrix(X_tr)
    G = nx.Graph()
    G.add_nodes_from(range(R.shape[0]))
    for i in range(R.shape[0]):
        for j in range(i + 1, R.shape[0]):
            if abs(R[i, j]) >= thr:
                G.add_edge(i, j)
    return [sorted(list(comp)) for comp in nx.connected_components(G) if len(comp) >= 2]


def augment_with_modules(X_scaled, clusters):
    if not clusters:
        return X_scaled
    mod_feats = np.column_stack([X_scaled[:, cl].mean(axis=1) for cl in clusters])
    return np.hstack([X_scaled, mod_feats])


def compute_ece(y_true, probs, n_bins=10):
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if mask.any():
            ece += np.mean(mask) * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)


def embed_proba(raw_proba, classes, n_classes):
    out = np.zeros((raw_proba.shape[0], n_classes), dtype=float)
    out[:, classes] = raw_proba
    row_sum = out.sum(axis=1, keepdims=True)
    return np.where(row_sum > 0, out / np.maximum(row_sum, 1e-12), 1.0 / n_classes)


def lac_split_conformal(y_cal, p_cal, y_te, p_te, alpha=0.10):
    """Exact Split Conformal LAC (Sadinle et al., 2019)."""
    cal_scores = 1.0 - p_cal[np.arange(len(y_cal)), y_cal]
    q = conformal_quantile(cal_scores, alpha)
    if np.isinf(q):
        pred_sets = np.ones_like(p_te, dtype=bool)
    else:
        pred_sets = (1.0 - p_te) <= q + 1e-12
    # Note: Do NOT force argmax if we want the exact guarantee; in LAC with finite q,
    # non-empty adjustment can only increase coverage slightly (and we ensure non-empty for usability).
    empty = pred_sets.sum(axis=1) == 0
    if empty.any():
        pred_sets[empty, p_te[empty].argmax(axis=1)] = True
    cov = float(np.mean(pred_sets[np.arange(len(y_te)), y_te]))
    sz = float(np.mean(pred_sets.sum(axis=1)))
    return cov, sz


def run_cv():
    X, styles, super_styles, feat_225 = load_data()
    le = LabelEncoder()
    y = le.fit_transform(styles)
    n_classes = len(le.classes_)

    le_sup = LabelEncoder()
    y_sup = le_sup.fit_transform(super_styles)
    n_sup = len(le_sup.classes_)
    fine_to_sup = np.array([le_sup.transform([SUPER_STYLE_MAP[c]])[0] for c in le.classes_])

    rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=42)
    splits = list(rskf.split(X, y))

    # Fixed random 80/20 proper-train/cal split strictly inside each outer training fold `tr`
    # Purely random split preserves exact exchangeability of (cal U {te}) given prop.
    prop_cal_splits = []
    for idx, (tr, te) in enumerate(splits):
        rng = np.random.default_rng(100 + idx)
        perm = rng.permutation(len(tr))
        n_cal = max(int(round(0.20 * len(tr))), 10)
        cal = tr[np.sort(perm[:n_cal])]
        prop = tr[np.sort(perm[n_cal:])]
        prop_cal_splits.append((prop, cal))

    cluster_cache = {}
    def get_clusters(idx_arr):
        key = hash(np.asarray(idx_arr).tobytes())
        if key not in cluster_cache:
            cluster_cache[key] = build_infold_clusters(X[idx_arr], thr=0.70)
        return cluster_cache[key]

    def prep_asinh(tr_i, ev_i, with_mod=False):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("asinh", FunctionTransformer(np.arcsinh, validate=False)),
            ("sc", StandardScaler()),
        ])
        Xtr = pipe.fit_transform(X[tr_i])
        Xev = pipe.transform(X[ev_i])
        if with_mod:
            cl = get_clusters(tr_i)
            Xtr = augment_with_modules(Xtr, cl)
            Xev = augment_with_modules(Xev, cl)
        return Xtr, Xev

    def prep_yj(tr_i, ev_i, with_mod=False):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("yj", PowerTransformer(method="yeo-johnson", standardize=True)),
        ])
        Xtr = pipe.fit_transform(X[tr_i])
        Xev = pipe.transform(X[ev_i])
        if with_mod:
            cl = get_clusters(tr_i)
            Xtr = augment_with_modules(Xtr, cl)
            Xev = augment_with_modules(Xev, cl)
        return Xtr, Xev

    def ridge_cls(tr_i, ev_i):
        Xtr, Xev = prep_asinh(tr_i, ev_i)
        m = RidgeClassifier(alpha=100.0).fit(Xtr, y[tr_i])
        df = m.decision_function(Xev)
        if df.ndim == 1:
            df = np.column_stack([-df, df])
        e = np.exp(df - df.max(axis=1, keepdims=True))
        return embed_proba(e / e.sum(axis=1, keepdims=True), m.classes_, n_classes)

    def et_cls(tr_i, ev_i):
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X[tr_i]); Xev = imp.transform(X[ev_i])
        m = ExtraTreesClassifier(n_estimators=400, min_samples_leaf=1, max_features="sqrt", random_state=42, n_jobs=-1)
        m.fit(Xtr, y[tr_i])
        return embed_proba(m.predict_proba(Xev), m.classes_, n_classes)

    def lda_asinh(tr_i, ev_i):
        Xtr, Xev = prep_asinh(tr_i, ev_i)
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr, y[tr_i])
        return embed_proba(m.predict_proba(Xev), m.classes_, n_classes)

    def lda_yj(tr_i, ev_i):
        Xtr, Xev = prep_yj(tr_i, ev_i)
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr, y[tr_i])
        return embed_proba(m.predict_proba(Xev), m.classes_, n_classes)

    def make_logreg(C):
        def fn(tr_i, ev_i):
            Xtr, Xev = prep_yj(tr_i, ev_i, with_mod=True)
            m = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(Xtr, y[tr_i])
            return embed_proba(m.predict_proba(Xev), m.classes_, n_classes)
        return fn

    def pls_da(tr_i, ev_i):
        Xtr, Xev = prep_yj(tr_i, ev_i)
        uniq = np.unique(y[tr_i])
        Ytr_oh = np.eye(n_classes)[y[tr_i]]
        pls = PLSRegression(n_components=min(18, len(uniq) - 1, Xtr.shape[0] - 2)).fit(Xtr, Ytr_oh)
        Ztr, Zev = pls.transform(Xtr), pls.transform(Xev)
        head = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Ztr, y[tr_i])
        return embed_proba(head.predict_proba(Zev), head.classes_, n_classes)

    def svc_rbf(tr_i, ev_i):
        Xtr, Xev = prep_yj(tr_i, ev_i, with_mod=True)
        m = SVC(C=3.0, kernel="rbf", probability=True, random_state=42).fit(Xtr, y[tr_i])
        return embed_proba(m.predict_proba(Xev), m.classes_, n_classes)

    def xgb_cls(tr_i, ev_i):
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X[tr_i]); Xev = imp.transform(X[ev_i])
        le_loc = LabelEncoder()
        y_loc = le_loc.fit_transform(y[tr_i])
        m = XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=3.0,
            random_state=42, verbosity=0, n_jobs=2
        ).fit(Xtr, y_loc)
        return embed_proba(m.predict_proba(Xev), le_loc.classes_, n_classes)

    def hier_cls(tr_i, ev_i):
        Xtr, Xev = prep_yj(tr_i, ev_i, with_mod=True)
        m_sup1 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr, y_sup[tr_i])
        m_sup2 = LogisticRegression(C=0.3, max_iter=1000).fit(Xtr, y_sup[tr_i])
        p_sup = 0.5 * embed_proba(m_sup1.predict_proba(Xev), m_sup1.classes_, n_sup) + \
                0.5 * embed_proba(m_sup2.predict_proba(Xev), m_sup2.classes_, n_sup)
        p_fine = np.zeros((len(ev_i), n_classes))
        for s_id in range(n_sup):
            mask_tr = (y_sup[tr_i] == s_id)
            if not mask_tr.any():
                continue
            sub_y = y[tr_i][mask_tr]
            uniq_sub = np.unique(sub_y)
            if len(uniq_sub) == 1:
                p_fine[:, uniq_sub[0]] = p_sup[:, s_id]
            else:
                sub_m1 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr[mask_tr], sub_y)
                sub_m2 = LogisticRegression(C=0.5, max_iter=1000).fit(Xtr[mask_tr], sub_y)
                sub_p = 0.5 * sub_m1.predict_proba(Xev) + 0.5 * sub_m2.predict_proba(Xev)
                for local_j, cls_id in enumerate(sub_m1.classes_):
                    p_fine[:, cls_id] = p_sup[:, s_id] * sub_p[:, local_j]
        row_s = p_fine.sum(axis=1, keepdims=True)
        return np.where(row_s > 0, p_fine / np.maximum(row_s, 1e-12), 1.0 / n_classes)

    model_specs = [
        ("ridge", "Ridge Classifier (alpha=100)", ridge_cls),
        ("et", "ExtraTrees (400)", et_cls),
        ("lda_asinh", "Shrinkage-LDA [asinh]", lda_asinh),
        ("lda_yj", "Shrinkage-LDA [Yeo-Johnson]", lda_yj),
        ("lr_0.1", "LogisticRegression (C=0.1) [YJ+Modules]", make_logreg(0.1)),
        ("lr_0.3", "LogisticRegression (C=0.3) [YJ+Modules]", make_logreg(0.3)),
        ("lr_1.0", "LogisticRegression (C=1.0) [YJ+Modules]", make_logreg(1.0)),
        ("pls_da", "PLS-DA (18) + Shrinkage-LDA", pls_da),
        ("svc_rbf", "RBF-SVC (C=3) [YJ+Modules]", svc_rbf),
        ("xgb", "XGBoost (d=3)", xgb_cls),
        ("hier", "Hierarchical 2-Level (Super5 -> Fine)", hier_cls),
    ]

    # Store full-tr predictions (for point metrics) AND prop-trained (cal, te) predictions (for exact Split Conformal LAC)
    bank = {k: {"rep_P": np.zeros((5, len(y), n_classes)), "p_cal": [], "p_te_prop": []} for k, _, _ in model_specs}
    n_mod_counts = []
    for idx, (tr, te) in enumerate(splits):
        rep = idx // 3
        prop, cal = prop_cal_splits[idx]
        ev_prop = np.concatenate([cal, te])
        n_mod_counts.append(len(get_clusters(tr)))
        for k, _, fn in model_specs:
            bank[k]["rep_P"][rep, te] = fn(tr, te)
            P_ev = fn(prop, ev_prop)
            bank[k]["p_cal"].append(P_ev[:len(cal)])
            bank[k]["p_te_prop"].append(P_ev[len(cal):])
        print(f"  Exp 2 fold {idx + 1}/15 done", flush=True)

    # Composite ensembles on BOTH full-tr and prop-trained predictions (strictly leak-free!)
    def make_blend(weights):
        rep_P = sum(w * bank[k]["rep_P"] for k, w in weights.items())
        rep_P = rep_P / np.maximum(rep_P.sum(axis=-1, keepdims=True), 1e-12)
        p_cal = []
        p_te_prop = []
        for idx in range(len(splits)):
            pc = sum(w * bank[k]["p_cal"][idx] for k, w in weights.items())
            pc = pc / np.maximum(pc.sum(axis=-1, keepdims=True), 1e-12)
            pt = sum(w * bank[k]["p_te_prop"][idx] for k, w in weights.items())
            pt = pt / np.maximum(pt.sum(axis=-1, keepdims=True), 1e-12)
            p_cal.append(pc); p_te_prop.append(pt)
        return {"rep_P": rep_P, "p_cal": p_cal, "p_te_prop": p_te_prop}

    bank["ens"] = make_blend({"lda_yj": 0.30, "lr_0.3": 0.30, "svc_rbf": 0.20, "et": 0.20})
    bank["hyb"] = make_blend({"ens": 0.65, "hier": 0.35})

    all_entries = [(k, lbl) for k, lbl, _ in model_specs] + [
        ("ens", "Ensemble: LDA + LogReg + SVC + ET"),
        ("hyb", "Hybrid: Flat Ensemble + Hierarchical"),
    ]

    results = []
    for k, lbl in all_entries:
        rep_P = bank[k]["rep_P"]
        accs, top3s, mf1s, lls, eces, sup_accs = [], [], [], [], [], []
        for rep in range(5):
            P = np.clip(rep_P[rep], 1e-7, 1.0)
            P = P / P.sum(axis=1, keepdims=True)
            yhat = P.argmax(axis=1)
            accs.append(accuracy_score(y, yhat))
            top3s.append(top_k_accuracy_score(y, P, k=3, labels=np.arange(n_classes)))
            mf1s.append(f1_score(y, yhat, average="macro"))
            lls.append(log_loss(y, P, labels=np.arange(n_classes)))
            eces.append(compute_ece(y, P))
            sup_accs.append(accuracy_score(y_sup, fine_to_sup[yhat]))
        cp_covs, cp_sizes = [], []
        for idx, (tr, te) in enumerate(splits):
            _, cal = prop_cal_splits[idx]
            cov, sz = lac_split_conformal(y[cal], bank[k]["p_cal"][idx], y[te], bank[k]["p_te_prop"][idx], alpha=0.10)
            cp_covs.append(cov); cp_sizes.append(sz)
        results.append({
            "model": lbl,
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "top3_mean": float(np.mean(top3s)),
            "macro_f1": float(np.mean(mf1s)),
            "super5_acc": float(np.mean(sup_accs)),
            "log_loss": float(np.mean(lls)),
            "ece": float(np.mean(eces)),
            "cp90_cov": float(np.mean(cp_covs)),
            "cp90_set_size": float(np.mean(cp_sizes)),
        })

    res_df = pd.DataFrame(results).sort_values("acc_mean", ascending=False).reset_index(drop=True)
    print(f"\nMean in-fold co-expression modules (|rho|>=0.70, size>=2): {np.mean(n_mod_counts):.1f} (min={min(n_mod_counts)}, max={max(n_mod_counts)})")
    print("\n=== Experiment 2: Style Classification Gate (5x3 Stratified CV, In-Fold Modules + Exact Split-Conformal LAC) ===")
    print(res_df.to_string(index=False))

    avg_P = bank["hyb"]["rep_P"].mean(axis=0)
    per_style = []
    for c_id, cname in enumerate(le.classes_):
        m = (y == c_id)
        per_style.append({
            "style": cname,
            "super_style": SUPER_STYLE_MAP[cname],
            "n": int(m.sum()),
            "top1_acc": float(np.mean(avg_P[m].argmax(axis=1) == c_id)),
            "top3_acc": float(np.mean([c_id in np.argsort(p)[::-1][:3] for p in avg_P[m]])),
        })
    ps_df = pd.DataFrame(per_style).sort_values("n", ascending=False)
    res_df.to_csv(os.path.join(RES_DIR, "exp2_style_gate.csv"), index=False)
    ps_df.to_csv(os.path.join(RES_DIR, "exp2_style_per_class.csv"), index=False)
    with open(os.path.join(RES_DIR, "exp2_style_gate.json"), "w", encoding="utf-8") as f:
        json.dump({
            "protocol": "5x3 stratified CV; co-expression clusters rebuilt in-fold from X[tr] Spearman |rho|>=0.70; "
                        "exact split-conformal LAC (random 20% cal split inside each training fold)",
            "summary": results,
            "per_style": per_style,
            "n_modules_mean": float(np.mean(n_mod_counts)),
        }, f, indent=2)


if __name__ == "__main__":
    run_cv()
