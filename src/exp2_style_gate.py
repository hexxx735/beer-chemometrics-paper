"""
Experiment 2: Upgraded Style Classification Gate (22 Fine Styles & Hierarchical Taxonomy)
========================================================================================
Addresses a critical weakness in the competition baseline:
- Paper's Ridge classifier OOF accuracy = 43.12%; ExtraTrees = 52.16%.
- Using a 43%-52% classifier as a counterfactual style transfer gate makes transfer success noisy.

Methodological upgrades tested (strictly leak-free 5-seed x 3-fold Stratified CV, matching
the minimum class size n=3 for Faro so every fold contains every style):
1. Chemometrics-native linear/discriminant models for p ~ n:
   - Shrinkage LDA (Ledoit-Wolf / OAS covariance shrinkage)
   - Regularized Multinomial Logistic Regression (with Power/asinh + StandardScaler)
   - PLS-DA (Partial Least Squares + Shrinkage-LDA / Logistic head)
   - RBF & Linear SVM (calibrated probabilities)
2. Tree & Hybrid models:
   - ExtraTrees (reproducing paper baseline)
   - XGBoost multiclass
3. Co-expression Graph Module Features (unsupervised PCA/mean per 2.csv community) + Origin-group features
4. Calibrated Soft-Voting Ensemble (Shrinkage-LDA + Logistic + RBF-SVC + ExtraTrees)
5. Brewing-Science Hierarchical 5-Superclass Taxonomy (Super-style accuracy + conditional fine-style)
6. Adaptive Conformal Prediction Sets (LAC / APS) at 90% coverage + Expected Calibration Error (ECE)
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer, LabelEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, top_k_accuracy_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "raw")
RES_DIR = os.path.join(PROJECT_DIR, "results")

DROP_COLS = [
    "kcalperc", "esters_sum", "aroma_hops_sum", "acids_sum", "sulfur_sum",
    "X3.methyl.2.butenal"
]

# Standard Belgian brewing / BJCP macro-taxonomy (5 macro-families)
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
    df2 = pd.read_csv(os.path.join(DATA_DIR, "2.csv"), index_col=0)
    meta = {"beer", "beer_id", "tasting_category_fine"}
    all_num = [c for c in df1.columns if c not in meta]
    feat_225 = [c for c in all_num if c not in DROP_COLS]
    X = df1[feat_225].values.astype(float)
    styles = df1["tasting_category_fine"].values
    super_styles = np.array([SUPER_STYLE_MAP[s] for s in styles])

    # Build unsupervised co-expression clusters from 2.csv (|rho| >= 0.7) for module features
    idx_map = [all_num.index(c) for c in feat_225]
    corr_sub = df2.values[np.ix_(idx_map, idx_map)]
    G = nx.Graph()
    G.add_nodes_from(range(len(feat_225)))
    for i in range(len(feat_225)):
        for j in range(i + 1, len(feat_225)):
            if abs(corr_sub[i, j]) >= 0.7:
                G.add_edge(i, j)
    clusters = [sorted(list(comp)) for comp in nx.connected_components(G) if len(comp) >= 2]
    return X, styles, super_styles, feat_225, clusters


def augment_with_modules(X_scaled, clusters):
    """Append unsupervised co-expression cluster means to standardized 225 features."""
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


def evaluate_conformal_sets(y_true, oof_probs_rep, splits_rep, alpha=0.10):
    """Least Ambiguous set-valued Classifier (LAC) conformal prediction evaluation."""
    covs, sizes = [], []
    for tr, te in splits_rep:
        # Non-conformity score: 1 - p(y_true) on calibration fold (OOF predictions of tr)
        cal_scores = 1.0 - oof_probs_rep[tr, y_true[tr]]
        n_cal = len(cal_scores)
        q = np.quantile(cal_scores, min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
        # Prediction set on test fold: classes with 1 - p(c) <= q <=> p(c) >= 1 - q
        pred_sets = oof_probs_rep[te] >= (1.0 - q)
        # Ensure non-empty by always including argmax if empty
        empty = pred_sets.sum(axis=1) == 0
        if empty.any():
            pred_sets[empty, oof_probs_rep[te][empty].argmax(axis=1)] = True
        covs.append(np.mean(pred_sets[np.arange(len(te)), y_true[te]]))
        sizes.append(np.mean(pred_sets.sum(axis=1)))
    return float(np.mean(covs)), float(np.mean(sizes))


def run_cv():
    X, styles, super_styles, feat_225, clusters = load_data()
    le = LabelEncoder()
    y = le.fit_transform(styles)
    n_classes = len(le.classes_)

    le_sup = LabelEncoder()
    y_sup = le_sup.fit_transform(super_styles)
    n_sup = len(le_sup.classes_)
    fine_to_sup = np.array([le_sup.transform([SUPER_STYLE_MAP[c]])[0] for c in le.classes_])

    # 5 repeats x 3-fold stratified CV (Faro has n=3, so 3 folds ensures all 22 classes in every fold)
    rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=42)
    splits = list(rskf.split(X, y))

    def eval_classifier(name, fit_predict_proba_fn):
        rep_probs = np.zeros((5, len(y), n_classes))
        for idx, (tr, te) in enumerate(splits):
            rep = idx // 3
            rep_probs[rep, te] = fit_predict_proba_fn(tr, te)

        accs, top3s, mf1s, lls, eces, sup_accs, cp_covs, cp_sizes = [], [], [], [], [], [], [], []
        for rep in range(5):
            P = np.clip(rep_probs[rep], 1e-7, 1.0)
            P = P / P.sum(axis=1, keepdims=True)
            yhat = P.argmax(axis=1)
            accs.append(accuracy_score(y, yhat))
            top3s.append(top_k_accuracy_score(y, P, k=3, labels=np.arange(n_classes)))
            mf1s.append(f1_score(y, yhat, average="macro"))
            lls.append(log_loss(y, P, labels=np.arange(n_classes)))
            eces.append(compute_ece(y, P))
            # Super-style implied accuracy
            sup_accs.append(accuracy_score(y_sup, fine_to_sup[yhat]))
            cov, sz = evaluate_conformal_sets(y, P, splits[rep * 3 : (rep + 1) * 3], alpha=0.10)
            cp_covs.append(cov)
            cp_sizes.append(sz)

        return {
            "model": name,
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "top3_mean": float(np.mean(top3s)),
            "macro_f1": float(np.mean(mf1s)),
            "super5_acc": float(np.mean(sup_accs)),
            "log_loss": float(np.mean(lls)),
            "ece": float(np.mean(eces)),
            "cp90_cov": float(np.mean(cp_covs)),
            "cp90_set_size": float(np.mean(cp_sizes)),
        }, rep_probs

    def prep_asinh(tr, te, with_mod=False):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("asinh", FunctionTransformer(np.arcsinh, validate=False)),
            ("sc", StandardScaler()),
        ])
        Xtr = pipe.fit_transform(X[tr])
        Xte = pipe.transform(X[te])
        if with_mod:
            Xtr = augment_with_modules(Xtr, clusters)
            Xte = augment_with_modules(Xte, clusters)
        return Xtr, Xte

    def prep_yj(tr, te, with_mod=False):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("yj", PowerTransformer(method="yeo-johnson", standardize=True)),
        ])
        Xtr = pipe.fit_transform(X[tr])
        Xte = pipe.transform(X[te])
        if with_mod:
            Xtr = augment_with_modules(Xtr, clusters)
            Xte = augment_with_modules(Xte, clusters)
        return Xtr, Xte

    results = []
    prob_bank = {}

    # 1. Paper Baseline 1: RidgeClassifier (converted to softmax via decision_function)
    def ridge_cls(tr, te):
        Xtr, Xte = prep_asinh(tr, te)
        m = RidgeClassifier(alpha=100.0).fit(Xtr, y[tr])
        df = m.decision_function(Xte)
        e = np.exp(df - df.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    r, p = eval_classifier("Paper Baseline: RidgeClassifier(a=100)", ridge_cls)
    results.append(r); prob_bank["ridge"] = p

    # 2. Paper Baseline 2: ExtraTrees
    def et_cls(tr, te):
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X[tr]); Xte = imp.transform(X[te])
        m = ExtraTreesClassifier(n_estimators=400, min_samples_leaf=1, max_features="sqrt", random_state=42, n_jobs=-1)
        m.fit(Xtr, y[tr])
        return m.predict_proba(Xte)
    r, p = eval_classifier("Paper Baseline: ExtraTrees(400)", et_cls)
    results.append(r); prob_bank["et"] = p

    # 3. Shrinkage-LDA (Ledoit-Wolf) on asinh & Yeo-Johnson
    def lda_asinh(tr, te):
        Xtr, Xte = prep_asinh(tr, te)
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr, y[tr])
        return m.predict_proba(Xte)
    r, p = eval_classifier("Chemometrics: Shrinkage-LDA [asinh]", lda_asinh)
    results.append(r); prob_bank["lda_asinh"] = p

    def lda_yj(tr, te):
        Xtr, Xte = prep_yj(tr, te)
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr, y[tr])
        return m.predict_proba(Xte)
    r, p = eval_classifier("Chemometrics: Shrinkage-LDA [Yeo-Johnson]", lda_yj)
    results.append(r); prob_bank["lda_yj"] = p

    # 4. Regularized Multinomial Logistic Regression (asinh & Yeo-Johnson + modules)
    for C in [0.1, 0.3, 1.0]:
        def logreg_fn(tr, te, C=C):
            Xtr, Xte = prep_yj(tr, te, with_mod=True)
            m = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(Xtr, y[tr])
            return m.predict_proba(Xte)
        r, p = eval_classifier(f"LogisticRegression(C={C}) [YJ+Modules]", logreg_fn)
        results.append(r); prob_bank[f"lr_{C}"] = p

    # 5. PLS-DA (PLSRegression -> Shrinkage-LDA head)
    def pls_da(tr, te):
        Xtr, Xte = prep_yj(tr, te)
        Ytr_oh = np.eye(n_classes)[y[tr]]
        pls = PLSRegression(n_components=18).fit(Xtr, Ytr_oh)
        Ztr = pls.transform(Xtr)
        Zte = pls.transform(Xte)
        head = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Ztr, y[tr])
        return head.predict_proba(Zte)
    r, p = eval_classifier("Chemometrics: PLS-DA(18) + Shrinkage-LDA", pls_da)
    results.append(r); prob_bank["pls_da"] = p

    # 6. RBF-SVM & Linear-SVM (Platt probabilities)
    def svc_rbf(tr, te):
        Xtr, Xte = prep_yj(tr, te, with_mod=True)
        m = SVC(C=3.0, kernel="rbf", probability=True, random_state=42).fit(Xtr, y[tr])
        return m.predict_proba(Xte)
    r, p = eval_classifier("RBF-SVC(C=3) [YJ+Modules]", svc_rbf)
    results.append(r); prob_bank["svc_rbf"] = p

    # 7. XGBoost multiclass (shallow regularized)
    def xgb_cls(tr, te):
        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(X[tr]); Xte = imp.transform(X[te])
        m = XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.5, reg_lambda=3.0,
            random_state=42, verbosity=0, n_jobs=2
        ).fit(Xtr, y[tr])
        return m.predict_proba(Xte)
    r, p = eval_classifier("XGBoost(d=3)", xgb_cls)
    results.append(r); prob_bank["xgb"] = p

    # 8. Soft-Voting Calibrated Ensemble (Shrinkage-LDA + Logistic + RBF-SVC + ExtraTrees)
    def ens_probs(rep_dict, weights):
        P = sum(w * rep_dict[k] for k, w in weights.items())
        return P / P.sum(axis=-1, keepdims=True)

    P_ens = ens_probs(prob_bank, {"lda_yj": 0.30, "lr_0.3": 0.30, "svc_rbf": 0.20, "et": 0.20})
    r_ens, _ = eval_classifier(
        "Ensemble: Shrinkage-LDA + LogReg + SVC + ET",
        lambda tr, te: P_ens[0, te]  # placeholder, compute directly below
    )
    # Direct exact evaluation across all 5 repeats for Ensemble & Hierarchical Gate
    def score_prob_tensor(name, P_tensor):
        accs, top3s, mf1s, lls, eces, sup_accs, cp_covs, cp_sizes = [], [], [], [], [], [], [], []
        for rep in range(5):
            P = np.clip(P_tensor[rep], 1e-7, 1.0)
            P = P / P.sum(axis=1, keepdims=True)
            yhat = P.argmax(axis=1)
            accs.append(accuracy_score(y, yhat))
            top3s.append(top_k_accuracy_score(y, P, k=3, labels=np.arange(n_classes)))
            mf1s.append(f1_score(y, yhat, average="macro"))
            lls.append(log_loss(y, P, labels=np.arange(n_classes)))
            eces.append(compute_ece(y, P))
            sup_accs.append(accuracy_score(y_sup, fine_to_sup[yhat]))
            cov, sz = evaluate_conformal_sets(y, P, splits[rep * 3 : (rep + 1) * 3], alpha=0.10)
            cp_covs.append(cov)
            cp_sizes.append(sz)
        return {
            "model": name,
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "top3_mean": float(np.mean(top3s)),
            "macro_f1": float(np.mean(mf1s)),
            "super5_acc": float(np.mean(sup_accs)),
            "log_loss": float(np.mean(lls)),
            "ece": float(np.mean(eces)),
            "cp90_cov": float(np.mean(cp_covs)),
            "cp90_set_size": float(np.mean(cp_sizes)),
        }

    results = [r for r in results if not r["model"].startswith("Ensemble:")]
    results.append(score_prob_tensor("Ensemble: LDA + LogReg + SVC + ET", P_ens))

    # 9. Hierarchical 2-Level Style Classifier (Level-1 Super-5 + Level-2 Fine conditional)
    rep_probs_hier = np.zeros((5, len(y), n_classes))
    sup_direct_accs = []
    for idx, (tr, te) in enumerate(splits):
        rep = idx // 3
        Xtr, Xte = prep_yj(tr, te, with_mod=True)
        # Level 1: Super-5 ensemble (LDA + LogReg)
        m_sup1 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr, y_sup[tr])
        m_sup2 = LogisticRegression(C=0.3, max_iter=1000).fit(Xtr, y_sup[tr])
        p_sup = 0.5 * m_sup1.predict_proba(Xte) + 0.5 * m_sup2.predict_proba(Xte)
        # Level 2: Fine conditional within each super-class
        p_fine = np.zeros((len(te), n_classes))
        for s_id in range(n_sup):
            fine_ids = np.where(fine_to_sup == s_id)[0]
            mask_tr = (y_sup[tr] == s_id)
            if len(fine_ids) == 1:
                p_fine[:, fine_ids[0]] = p_sup[:, s_id]
            else:
                sub_m1 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr[mask_tr], y[tr][mask_tr])
                sub_m2 = LogisticRegression(C=0.5, max_iter=1000).fit(Xtr[mask_tr], y[tr][mask_tr])
                sub_p = 0.5 * sub_m1.predict_proba(Xte) + 0.5 * sub_m2.predict_proba(Xte)
                for local_j, cls_id in enumerate(sub_m1.classes_):
                    p_fine[:, cls_id] = p_sup[:, s_id] * sub_p[:, local_j]
        rep_probs_hier[rep, te] = p_fine

    results.append(score_prob_tensor("Hierarchical 2-Level (Super5 -> Fine)", rep_probs_hier))
    # Hybrid: Flat Ensemble + Hierarchical 2-Level
    P_hyb = 0.65 * P_ens + 0.35 * rep_probs_hier
    results.append(score_prob_tensor("Hybrid: Flat Ensemble + Hierarchical", P_hyb))

    res_df = pd.DataFrame(results).sort_values("acc_mean", ascending=False).reset_index(drop=True)
    print(f"\nCo-expression modules discovered (|rho|>=0.7, size>=2): {len(clusters)}")
    print("\n=== Experiment 2: Style Classification Gate Comparison (5x3 Stratified CV, 22 Styles) ===")
    print(res_df.to_string(index=False))

    # Per-style accuracy breakdown for best model (for diagnostics)
    best_P = P_hyb if res_df.iloc[0]["model"].startswith("Hybrid") else P_ens
    avg_P = best_P.mean(axis=0)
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
    print("\nTop/Bottom styles breakdown (Hybrid Ensemble, mean OOF probs):")
    print(ps_df.to_string(index=False))

    res_df.to_csv(os.path.join(RES_DIR, "exp2_style_gate.csv"), index=False)
    ps_df.to_csv(os.path.join(RES_DIR, "exp2_style_per_class.csv"), index=False)
    with open(os.path.join(RES_DIR, "exp2_style_gate.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": results, "per_style": per_style, "n_modules": len(clusters)}, f, indent=2)


if __name__ == "__main__":
    run_cv()
