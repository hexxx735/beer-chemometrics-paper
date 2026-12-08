"""
Experiment 4: Deconfounded & Graph-Grouped Stability Attribution
              + Semi-Synthetic Ground-Truth Oracle Simulation
================================================================
Addresses two critical limitations of competition Q2:
1. Disconnection between the 2.csv co-expression graph and feature attribution:
   Strongly collinear compounds (|rho| >= 0.7) split linear weights and reduce node-level
   bootstrap stability. Module-level + Graph-Laplacian attribution resolves collinearity dilution.
2. Style confounding:
   The competition paper noted that within-style demeaning dropped Top-3 Jaccard to 0.314,
   showing that standard Ridge mixes "style markers" with "direct within-style flavor drivers".
   We use Double/Debiased ML (FWL style orthogonalization) + Complementary Half-Sample Stability
   Selection to rigorously disentangle Style-Invariant Drivers vs Style-Confounded Markers.

Includes TWO parts:
- Part A (Semi-Synthetic Oracle Simulation on REAL beer covariance & REAL 22 styles, 30 trials):
  Evaluates exact Ground-Truth Recall@5, Precision@5, Module-Recall@3, and FDR under controlled
  collinearity + style confounding across:
  (1) Marginal Spearman, (2) Plain Ridge (Baseline), (3) ET Importance,
  (4) Style-Deconfounded Ridge, (5) Proposed Deconfounded Graph-Grouped Stability Attribution.
- Part B (Real 250-Beer Chemical-Sensory Analysis across all 50 sensory targets):
  Quantifies module-level vs node-level complementary half-sample stability, disentangles
  Style-Invariant Direct Drivers vs Style-Confounded Markers, and checks cross-method Jaccard
  (Linear vs Nonlinear ExtraTrees) and domain-origin alignment (Hops/Yeast/Malt/Others from 8.xlsx).
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leakfree_protocol import spearman_matrix
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor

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
    sens_50 = [c for c in df4.columns if c not in meta]

    X_raw = df1[feat_225].values.astype(float)
    Y = df4[sens_50].values.astype(float)
    styles = df1["tasting_category_fine"].values

    # Compute unsupervised feature-only Spearman graph directly from aligned X_raw columns (no 2.csv)
    R_x = spearman_matrix(X_raw)
    np.fill_diagonal(R_x, 0.0)

    # Normalized Laplacian at |rho| >= 0.5 for Graph-Laplacian regression
    A_x = np.where(R_x >= 0.5, R_x, 0.0)
    d_x = A_x.sum(axis=1)
    inv_sq = np.where(d_x > 0, 1.0 / np.sqrt(d_x), 0.0)
    L_x = np.eye(len(feat_225)) - (inv_sq[:, None] * A_x * inv_sq[None, :])
    L_x[d_x == 0, d_x == 0] = 0.0

    # Connected components at |rho| >= 0.7 (modules/clusters matching paper's primary threshold)
    G = nx.Graph()
    G.add_nodes_from(range(len(feat_225)))
    for i in range(len(feat_225)):
        for j in range(i + 1, len(feat_225)):
            if abs(R_x[i, j]) >= 0.7:
                G.add_edge(i, j)
    comps = [sorted(list(c)) for c in nx.connected_components(G)]
    node_to_mod = {}
    for mid, comp in enumerate(comps):
        for node in comp:
            node_to_mod[node] = mid

    # Origin metadata from 8.xlsx
    origin_map = dict(zip(st["field_name_R"], st["origin_paper"]))
    short_map = dict(zip(st["field_name_R"], st["chemical_name_short"]))
    return X_raw, Y, styles, feat_225, sens_50, L_x, R_x, comps, node_to_mod, origin_map, short_map


def preprocess(X_raw):
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("asinh", FunctionTransformer(np.arcsinh, validate=False)),
        ("sc", StandardScaler()),
    ])
    return pipe.fit_transform(X_raw)


def style_orthogonalize(X, Y, styles):
    """
    Frisch-Waugh-Lovell (DML) style orthogonalization:
    Removes style fixed effects from both X and Y with empirical Bayes shrinkage for tiny styles (n<=4)
    so within-style variance isn't wiped out on Faro (n=3) / Brut (n=4).
    """
    X_orth = X.copy()
    Y_orth = Y.copy()
    global_x = X.mean(axis=0)
    global_y = Y.mean(axis=0)
    for st_name in np.unique(styles):
        m = (styles == st_name)
        n_s = m.sum()
        # Empirical Bayes shrinkage factor n_s / (n_s + 2) prevents over-demeaning n=3 styles
        shrink = n_s / (n_s + 2.0)
        mu_x = shrink * X[m].mean(axis=0) + (1.0 - shrink) * global_x
        mu_y = shrink * Y[m].mean(axis=0) + (1.0 - shrink) * global_y
        X_orth[m] = X[m] - mu_x
        Y_orth[m] = Y[m] - mu_y
    return X_orth, Y_orth


def graph_ridge_coef(X, y, L_x, lam0=150.0, lamX=300.0):
    p = X.shape[1]
    A = X.T @ X + lam0 * np.eye(p) + lamX * L_x
    return np.linalg.solve(A, X.T @ y)


def run_part_a_semisynthetic(X_scaled, styles, L_x, comps, node_to_mod, n_trials=30):
    """
    Semi-synthetic ground-truth oracle simulation on REAL beer feature matrix X_scaled & REAL 22 styles.
    Constructs y = X @ beta_true + gamma * style_effect + noise, where:
    - beta_true has 5 true causal compounds drawn from distinct co-expression modules (including
      multi-node collinear clusters to realistically stress-test collinearity splitting!)
    - style_effect correlates with real styles (confounding!), creating strong spurious marginal
      correlations with style-marker compounds that are NOT in beta_true!
    """
    rng = np.random.default_rng(2026)
    n, p = X_scaled.shape
    uniq_styles = np.unique(styles)
    multi_mods = [m_id for m_id, comp in enumerate(comps) if len(comp) >= 2]
    single_mods = [m_id for m_id, comp in enumerate(comps) if len(comp) == 1]

    methods = [
        "1. Marginal Spearman",
        "2. Plain Ridge (Baseline)",
        "3. ExtraTrees Importance",
        "4. Deconfounded Ridge (DML only)",
        "5. Proposed: Deconfounded Graph-Grouped Stability",
    ]
    records = {m: {"node_tpr5": [], "mod_tpr3": [], "mod_fdr3": [], "node_top3_hit": []} for m in methods}

    for trial in range(n_trials):
        # Pick 3 true modules from collinear clusters (>=2 nodes) + 2 singletons => 5 true causal modules
        chosen_multi = rng.choice(multi_mods, size=3, replace=False)
        chosen_single = rng.choice(single_mods, size=2, replace=False)
        true_mods = set(chosen_multi.tolist() + chosen_single.tolist())
        true_nodes = []
        for mid in true_mods:
            true_nodes.append(int(rng.choice(comps[mid])))
        true_nodes_set = set(true_nodes)

        beta = np.zeros(p)
        signs = rng.choice([-1.0, 1.0], size=len(true_nodes))
        beta[true_nodes] = signs * rng.uniform(0.55, 0.90, size=len(true_nodes))

        # Strong realistic style confounding (std ~ 1.4x signal)
        style_vals = {s: rng.normal(0.0, 1.4) for s in uniq_styles}
        s_eff = np.array([style_vals[s] for s in styles])

        signal = X_scaled @ beta
        signal = signal / (np.std(signal) + 1e-8)
        y_sim = signal + 1.15 * s_eff + rng.normal(0.0, 0.65, size=n)

        def score_ranking(node_scores, mod_scores=None):
            top5_nodes = set(np.argsort(node_scores)[::-1][:5].tolist())
            top3_nodes = set(np.argsort(node_scores)[::-1][:3].tolist())
            node_tpr5 = len(top5_nodes & true_nodes_set) / len(true_nodes_set)
            node_top3_hit = len(top3_nodes & true_nodes_set) / 3.0
            if mod_scores is None:
                # Induced top-3 unique modules from node ranking
                seen_mods = []
                for idx in np.argsort(node_scores)[::-1]:
                    m_id = node_to_mod[int(idx)]
                    if m_id not in seen_mods:
                        seen_mods.append(m_id)
                    if len(seen_mods) == 3:
                        break
                top3_mods = set(seen_mods)
            else:
                top3_mods = set(np.argsort(mod_scores)[::-1][:3].tolist())
            mod_tpr3 = len(top3_mods & true_mods) / 3.0  # precision/recall @ top-3 modules
            mod_fdr3 = 1.0 - mod_tpr3
            return node_tpr5, mod_tpr3, mod_fdr3, node_top3_hit

        # 1. Marginal Spearman
        sp_scores = np.array([abs(spearmanr(X_scaled[:, j], y_sim)[0]) for j in range(p)])
        sp_scores = np.nan_to_num(sp_scores, 0.0)
        for k, v in zip(["node_tpr5", "mod_tpr3", "mod_fdr3", "node_top3_hit"], score_ranking(sp_scores)):
            records[methods[0]][k].append(v)

        # 2. Plain Ridge (Baseline, alpha=1000)
        w_r = np.abs(Ridge(alpha=1000.0).fit(X_scaled, y_sim).coef_)
        for k, v in zip(["node_tpr5", "mod_tpr3", "mod_fdr3", "node_top3_hit"], score_ranking(w_r)):
            records[methods[1]][k].append(v)

        # 3. ExtraTrees Importance
        et_imp = ExtraTreesRegressor(n_estimators=120, max_features=0.5, min_samples_leaf=2, random_state=trial, n_jobs=-1).fit(X_scaled, y_sim).feature_importances_
        for k, v in zip(["node_tpr5", "mod_tpr3", "mod_fdr3", "node_top3_hit"], score_ranking(et_imp)):
            records[methods[2]][k].append(v)

        # 4. Deconfounded Ridge (DML only, no graph)
        X_o, y_o = style_orthogonalize(X_scaled, y_sim[:, None], styles)
        y_o = y_o.ravel()
        w_dr = np.abs(Ridge(alpha=300.0).fit(X_o, y_o).coef_)
        for k, v in zip(["node_tpr5", "mod_tpr3", "mod_fdr3", "node_top3_hit"], score_ranking(w_dr)):
            records[methods[3]][k].append(v)

        # 5. Proposed: Deconfounded Size-Normalized Module Stability Selection (30 complementary half-samples)
        n_mods = len(comps)
        mod_freq = np.zeros(n_mods)
        node_freq = np.zeros(p)
        for b in range(15):
            perm = rng.permutation(n)
            for half in (perm[: n // 2], perm[n // 2 :]):
                Xh, yh = style_orthogonalize(X_scaled[half], y_sim[half, None], styles[half])
                yh = yh.ravel()
                # Mild Graph-Laplacian regularization (lamX=40 avoids over-smearing singletons)
                w_g = np.abs(graph_ridge_coef(Xh, yh, L_x, lam0=200.0, lamX=40.0))
                top5 = np.argsort(w_g)[::-1][:5]
                node_freq[top5] += 1.0
                # Size-normalized module score: max(|w|) inside cluster (eliminates sqrt(|C|) big-cluster bias!)
                m_energy = np.array([np.max(w_g[comp]) for comp in comps])
                top3_m = np.argsort(m_energy)[::-1][:3]
                mod_freq[top3_m] += 1.0
        node_freq /= 30.0
        mod_freq /= 30.0
        w_full = np.abs(graph_ridge_coef(X_o, y_o, L_x, lam0=200.0, lamX=40.0))
        m_full = np.array([np.max(w_full[comp]) for comp in comps])
        node_score_prop = node_freq + 1e-3 * (w_full / (w_full.max() + 1e-8))
        mod_score_prop = mod_freq + 1e-3 * (m_full / (m_full.max() + 1e-8))
        for k, v in zip(["node_tpr5", "mod_tpr3", "mod_fdr3", "node_top3_hit"], score_ranking(node_score_prop, mod_score_prop)):
            records[methods[4]][k].append(v)

    sim_rows = []
    for m in methods:
        sim_rows.append({
            "method": m,
            "node_TPR@5": float(np.mean(records[m]["node_tpr5"])),
            "node_Prec@3": float(np.mean(records[m]["node_top3_hit"])),
            "module_Prec@3": float(np.mean(records[m]["mod_tpr3"])),
            "module_FDR@3": float(np.mean(records[m]["mod_fdr3"])),
        })
    return pd.DataFrame(sim_rows)


def run_part_b_real_beer(X_scaled, Y, styles, feat_225, sens_50, L_x, comps, node_to_mod, origin_map, short_map):
    """
    Real 250-beer attribution across all 50 sensory targets:
    Compares Plain Ridge vs Deconfounded Graph-Grouped Stability (40 complementary half-samples = 80 runs)
    vs Nonlinear ExtraTrees (for cross-method Jaccard).
    """
    rng = np.random.default_rng(42)
    n, p = X_scaled.shape
    q = Y.shape[1]
    n_mods = len(comps)
    n_pairs = 40  # 80 half-sample runs

    # Pre-generate complementary half-sample splits
    halves = []
    for _ in range(n_pairs):
        perm = rng.permutation(n)
        halves.append(perm[: n // 2])
        halves.append(perm[n // 2 :])

    # 1. Plain Ridge (lam0=1000) & Penalty-Matched Raw Graph Ridge (lam0=250, lamX=40)
    plain_node_cnt = np.zeros((q, p))
    plain_mod_cnt = np.zeros((q, n_mods))
    raw_matched_mod_cnt = np.zeros((q, n_mods))
    # 2. Group-Adjusted Graph-Laplacian half-sample stability (lam0=250, lamX=40)
    prop_node_cnt = np.zeros((q, p))
    prop_mod_cnt = np.zeros((q, n_mods))

    for idx_h in halves:
        Xh = X_scaled[idx_h]
        Yh = Y[idx_h]
        sh = styles[idx_h]
        Yc_h = Yh - Yh.mean(axis=0)
        # Plain Ridge (lam0=1000)
        A_plain = Xh.T @ Xh + 1000.0 * np.eye(p)
        W_plain = np.abs(np.linalg.solve(A_plain, Xh.T @ Yc_h))  # (p, q)

        # Penalty-matched Raw Graph Ridge (lam0=250, lamX=40, NO group adjustment -> isolates pure group adjustment!)
        A_raw_m = Xh.T @ Xh + 250.0 * np.eye(p) + 40.0 * L_x
        W_raw_m = np.abs(np.linalg.solve(A_raw_m, Xh.T @ Yc_h))

        # Group-Adjusted + mild Graph-Laplacian (identical penalty: lam0=250, lamX=40!)
        Xho, Yho = style_orthogonalize(Xh, Yh, sh)
        A_prop = Xho.T @ Xho + 250.0 * np.eye(p) + 40.0 * L_x
        W_prop = np.abs(np.linalg.solve(A_prop, Xho.T @ Yho))  # (p, q)

        for j in range(q):
            plain_node_cnt[j, np.argsort(W_plain[:, j])[::-1][:3]] += 1
            prop_node_cnt[j, np.argsort(W_prop[:, j])[::-1][:3]] += 1
            mp = np.array([np.max(W_plain[comp, j]) for comp in comps])
            mrm = np.array([np.max(W_raw_m[comp, j]) for comp in comps])
            mg = np.array([np.max(W_prop[comp, j]) for comp in comps])
            plain_mod_cnt[j, np.argsort(mp)[::-1][:3]] += 1
            raw_matched_mod_cnt[j, np.argsort(mrm)[::-1][:3]] += 1
            prop_mod_cnt[j, np.argsort(mg)[::-1][:3]] += 1

    n_runs = len(halves)
    plain_node_pi = plain_node_cnt / n_runs
    plain_mod_pi = plain_mod_cnt / n_runs
    raw_matched_mod_pi = raw_matched_mod_cnt / n_runs
    prop_node_pi = prop_node_cnt / n_runs
    prop_mod_pi = prop_mod_cnt / n_runs

    # Full-sample rankings for cross-method Jaccard (Plain Ridge vs Deconfounded Graph vs Nonlinear ET)
    W_plain_full = np.abs(np.linalg.solve(X_scaled.T @ X_scaled + 1000.0 * np.eye(p), X_scaled.T @ (Y - Y.mean(axis=0))))
    Xo_full, Yo_full = style_orthogonalize(X_scaled, Y, styles)
    W_prop_full = np.abs(np.linalg.solve(Xo_full.T @ Xo_full + 250.0 * np.eye(p) + 40.0 * L_x, Xo_full.T @ Yo_full))

    # Nonlinear ExtraTrees (both raw and deconfounded) for per-target importance
    et_raw_top3_nodes, et_raw_top3_mods = [], []
    et_dec_top3_nodes, et_dec_top3_mods = [], []
    for j in range(q):
        imp_r = ExtraTreesRegressor(n_estimators=120, max_features=0.5, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(X_scaled, Y[:, j]).feature_importances_
        imp_d = ExtraTreesRegressor(n_estimators=120, max_features=0.5, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(Xo_full, Yo_full[:, j]).feature_importances_
        et_raw_top3_nodes.append(set(np.argsort(imp_r)[::-1][:3].tolist()))
        et_dec_top3_nodes.append(set(np.argsort(imp_d)[::-1][:3].tolist()))
        et_raw_top3_mods.append(set(np.argsort([np.max(imp_r[c]) for c in comps])[::-1][:3].tolist()))
        et_dec_top3_mods.append(set(np.argsort([np.max(imp_d[c]) for c in comps])[::-1][:3].tolist()))

    def jaccard(a, b):
        return len(a & b) / len(a | b) if (a | b) else 0.0

    # Summary statistics across 50 targets x 3 slots = 150 Top-3 slots
    def top3_pi_stats(pi_mat):
        # For each target, take top-3 stability probabilities
        top3_vals = np.sort(pi_mat, axis=1)[:, -3:]  # (50, 3)
        return {
            "mean_top3_pi": float(top3_vals.mean()),
            "slots_ge_0.6": int((top3_vals >= 0.6).sum()),
            "slots_ge_0.7": int((top3_vals >= 0.7).sum()),
            "slots_ge_0.8": int((top3_vals >= 0.8).sum()),
            "targets_with_ge1_stable0.6": int((top3_vals.max(axis=1) >= 0.6).sum()),
        }

    # Cross-method Jaccard (Linear vs Nonlinear ExtraTrees) at node-level vs module-level
    j_plain_et_node = np.mean([jaccard(set(np.argsort(W_plain_full[:, j])[::-1][:3]), et_raw_top3_nodes[j]) for j in range(q)])
    j_plain_et_mod = np.mean([
        jaccard(set(np.argsort([np.max(W_plain_full[c, j]) for c in comps])[::-1][:3]), et_raw_top3_mods[j])
        for j in range(q)
    ])
    j_prop_et_node = np.mean([jaccard(set(np.argsort(W_prop_full[:, j])[::-1][:3]), et_dec_top3_nodes[j]) for j in range(q)])
    j_prop_et_mod = np.mean([
        jaccard(set(np.argsort([np.max(W_prop_full[c, j]) for c in comps])[::-1][:3]), et_dec_top3_mods[j])
        for j in range(q)
    ])

    # Compare penalty-matched raw graph Ridge (lam0=250, lamX=40) vs group-adjusted graph Ridge (lam0=250, lamX=40)
    # Holding regularization strictly identical isolates the pure effect of empirical-Bayes group adjustment!
    driver_rows = []
    for j, sname in enumerate(sens_50):
        top_m_raw = np.argsort(raw_matched_mod_pi[j])[::-1][:3]
        top_m_prop = np.argsort(prop_mod_pi[j])[::-1][:3]
        for mid in set(top_m_raw.tolist()) | set(top_m_prop.tolist()):
            p_raw = float(raw_matched_mod_pi[j, mid])
            p_plain = float(plain_mod_pi[j, mid])
            p_dec = float(prop_mod_pi[j, mid])
            if p_raw >= 0.60 or p_dec >= 0.60:
                best_idx = comps[mid][int(np.argmax(W_prop_full[comps[mid], j]))]
                rep_name = feat_225[best_idx]
                cat = (
                    "Group-Adjusted Stable Association" if (p_raw >= 0.60 and p_dec >= 0.60)
                    else ("Adjusted-Only Stable Association" if p_dec >= 0.60 and p_raw < 0.60
                          else "Raw-Only Group-Attenuated Marker")
                )
                driver_rows.append({
                    "sensory": sname,
                    "module_id": int(mid),
                    "module_size": len(comps[mid]),
                    "rep_compound": rep_name,
                    "short_name": str(short_map.get(rep_name, rep_name)),
                    "origin": str(origin_map.get(rep_name, "Unknown")),
                    "pi_plain_ridge_mod": p_plain,
                    "pi_raw_mod": p_raw,
                    "pi_deconf_mod": p_dec,
                    "pi_shift": p_dec - p_raw,
                    "category": cat,
                })
    drv_df = pd.DataFrame(driver_rows).sort_values(["category", "pi_deconf_mod"], ascending=[True, False])

    summary = {
        "n_nodes": p,
        "n_modules": n_mods,
        "protocol_note": "Raw vs group-adjusted stability both use identical penalties (lam0=250, lamX=40) on the same 40 complementary half-sample pairs.",
        "plain_node_stability": top3_pi_stats(plain_node_pi),
        "plain_module_stability": top3_pi_stats(plain_mod_pi),
        "raw_matched_module_stability": top3_pi_stats(raw_matched_mod_pi),
        "deconf_graph_node_stability": top3_pi_stats(prop_node_pi),
        "deconf_graph_module_stability": top3_pi_stats(prop_mod_pi),
        "cross_method_jaccard": {
            "plain_vs_ET_node": float(j_plain_et_node),
            "plain_vs_ET_module": float(j_plain_et_mod),
            "deconfGraph_vs_ET_node": float(j_prop_et_node),
            "deconfGraph_vs_ET_module": float(j_prop_et_mod),
        },
        "driver_taxonomy_counts": drv_df["category"].value_counts().to_dict(),
    }
    return summary, drv_df


def main():
    X_raw, Y, styles, feat_225, sens_50, L_x, R_x, comps, node_to_mod, origin_map, short_map = load_data()
    X_scaled = preprocess(X_raw)

    print("=== Experiment 4A: Semi-Synthetic Ground-Truth Oracle Simulation (30 trials, REAL 225-dim covariance + 22 styles) ===")
    sim_df = run_part_a_semisynthetic(X_scaled, styles, L_x, comps, node_to_mod, n_trials=30)
    print(sim_df.to_string(index=False))

    print("\n=== Experiment 4B: Real 250-Beer Group-Adjusted Graph-Grouped Attribution (50 targets, Penalty-Matched) ===")
    real_sum, drv_df = run_part_b_real_beer(X_scaled, Y, styles, feat_225, sens_50, L_x, comps, node_to_mod, origin_map, short_map)
    print(json.dumps(real_sum, indent=2))
    print("\nTop 15 Group-Adjusted Stable Associations (pi >= 0.60 in both penalty-matched raw and adjusted fits):")
    inv_df = drv_df[drv_df["category"] == "Group-Adjusted Stable Association"].head(15)
    print(inv_df[["sensory", "rep_compound", "origin", "module_size", "pi_raw_mod", "pi_deconf_mod"]].to_string(index=False))
    print("\nTop 10 Raw-Only Group-Attenuated Markers (high raw pi >= 0.60, collapse after group adjustment):")
    conf_df = drv_df[drv_df["category"] == "Raw-Only Group-Attenuated Marker"].sort_values("pi_shift").head(10)
    print(conf_df[["sensory", "rep_compound", "origin", "module_size", "pi_raw_mod", "pi_deconf_mod", "pi_shift"]].to_string(index=False))

    sim_df.to_csv(os.path.join(RES_DIR, "exp4_semisynthetic_oracle.csv"), index=False)
    drv_df.to_csv(os.path.join(RES_DIR, "exp4_real_driver_taxonomy.csv"), index=False)
    with open(os.path.join(RES_DIR, "exp4_attribution_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"semisynthetic": sim_df.to_dict(orient="records"), "real_beer": real_sum}, f, indent=2)


if __name__ == "__main__":
    main()
