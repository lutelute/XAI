"""
Case 1: UC の XAI 分析
========================
SHAP, LIME, Permutation Importance, PDP を適用し、
発電機起動停止判断の根拠を分析する。
"""

import os, sys, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def main():
    with open(os.path.join(RESULTS_DIR, "uc_artifacts.pkl"), "rb") as f:
        art = pickle.load(f)

    rf = art["rf"]
    gb = art["gb"]
    X_train, X_test = art["X_train"], art["X_test"]
    y_train, y_test = art["y_train"], art["y_test"]
    feat = art["feature_names"]

    print("=" * 60)
    print("Case 1: Unit Commitment XAI Analysis")
    print("=" * 60)

    # ===== 1. SHAP =====
    print("\n--- SHAP (TreeSHAP) ---")
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_test[:2000])
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values
    if sv.ndim == 3:
        sv = sv[:, :, 1]

    # Beeswarm
    plt.figure(figsize=(14, 10))
    shap.summary_plot(sv, X_test[:2000], feature_names=feat, show=False)
    plt.title("SHAP: UC Commitment Decision Factors", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "uc_shap_beeswarm.png"), dpi=150)
    plt.close()
    print("  saved: uc_shap_beeswarm.png")

    # Bar
    plt.figure(figsize=(14, 8))
    shap.summary_plot(sv, X_test[:2000], feature_names=feat, plot_type="bar", show=False)
    plt.title("SHAP: Feature Importance for UC", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "uc_shap_bar.png"), dpi=150)
    plt.close()
    print("  saved: uc_shap_bar.png")

    # Top features
    mean_shap = np.mean(np.abs(sv), axis=0)
    top_idx = np.argsort(mean_shap)[::-1]
    print("\n  Feature Importance Top 10:")
    for rank, idx in enumerate(top_idx[:10], 1):
        print(f"    {rank:2d}. {feat[idx]:25s}  {mean_shap[idx]:.4f}")

    # Dependence plot: top 2
    for i in range(2):
        fidx = int(top_idx[i])
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(fidx, sv, X_test[:2000], feature_names=feat, show=False)
        plt.title(f"SHAP Dependence: {feat[fidx]}", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f"uc_shap_dep_{feat[fidx]}.png"), dpi=150)
        plt.close()
        print(f"  saved: uc_shap_dep_{feat[fidx]}.png")

    # Waterfall: 起動と停止の例
    for label_name, target_val in [("commit", 1), ("stop", 0)]:
        indices = np.where(y_test[:2000] == target_val)[0]
        if len(indices) == 0:
            continue
        idx = indices[0]
        sv_single = sv[idx]
        if sv_single.ndim > 1:
            sv_single = sv_single[:, 1] if sv_single.shape[-1] > 1 else sv_single.ravel()
        base = explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = float(base[1]) if len(base) > 1 else float(base[0])
        exp = shap.Explanation(
            values=sv_single, base_values=base,
            data=X_test[idx], feature_names=list(feat),
        )
        plt.figure(figsize=(12, 8))
        shap.plots.waterfall(exp, show=False)
        plt.title(f"SHAP Waterfall: {label_name} decision", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f"uc_shap_waterfall_{label_name}.png"), dpi=150)
        plt.close()
        print(f"  saved: uc_shap_waterfall_{label_name}.png")

    # ===== 2. LIME =====
    print("\n--- LIME ---")
    lime_exp = LimeTabularExplainer(
        X_train, feature_names=list(feat),
        class_names=["Stop", "Commit"],
        discretize_continuous=True, random_state=42,
    )
    for label_name, target_val in [("commit", 1), ("stop", 0)]:
        indices = np.where(y_test == target_val)[0]
        idx = indices[0]
        exp = lime_exp.explain_instance(X_test[idx], rf.predict_proba, num_features=10)
        fig = exp.as_pyplot_figure()
        fig.set_size_inches(12, 6)
        plt.title(f"LIME: {label_name} decision", fontsize=13)
        plt.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"uc_lime_{label_name}.png"), dpi=150)
        plt.close(fig)
        print(f"  saved: uc_lime_{label_name}.png")

    # LIME global
    n_lime = 200
    lime_weights = {fn: [] for fn in feat}
    for i in range(n_lime):
        exp = lime_exp.explain_instance(X_test[i], rf.predict_proba, num_features=len(feat), num_samples=300)
        wmap = exp.as_map()
        if 1 in wmap:
            for fidx, w in wmap[1]:
                lime_weights[feat[fidx]].append(abs(w))
    lime_imp = {fn: np.mean(ws) if ws else 0 for fn, ws in lime_weights.items()}
    sorted_lime = sorted(lime_imp.items(), key=lambda x: x[1], reverse=True)

    fig, ax = plt.subplots(figsize=(12, 8))
    top_n = 15
    names = [x[0] for x in sorted_lime[:top_n]][::-1]
    vals = [x[1] for x in sorted_lime[:top_n]][::-1]
    ax.barh(names, vals, color=plt.cm.viridis(np.linspace(0.3, 0.9, top_n)))
    ax.set_xlabel("Mean |LIME Weight|")
    ax.set_title("LIME: Global Feature Importance for UC")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "uc_lime_global.png"), dpi=150)
    plt.close()
    print("  saved: uc_lime_global.png")

    # ===== 3. Permutation Importance =====
    print("\n--- Permutation Importance ---")
    perm = permutation_importance(rf, X_test, y_test, n_repeats=20, random_state=42, n_jobs=-1)
    sorted_perm = np.argsort(perm.importances_mean)[::-1]

    fig, ax = plt.subplots(figsize=(12, 8))
    top_n = 15
    idx_p = sorted_perm[:top_n][::-1]
    ax.barh([feat[i] for i in idx_p], perm.importances_mean[idx_p],
            xerr=perm.importances_std[idx_p], color="steelblue", alpha=0.8)
    ax.set_xlabel("Mean Accuracy Decrease")
    ax.set_title("Permutation Importance: UC (RandomForest)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "uc_permutation.png"), dpi=150)
    plt.close()
    print("  saved: uc_permutation.png")

    print("\n  Permutation Top 10:")
    for rank, idx in enumerate(sorted_perm[:10], 1):
        print(f"    {rank:2d}. {feat[idx]:25s}  {perm.importances_mean[idx]:.4f}")

    # ===== 4. PDP =====
    print("\n--- PDP / ICE ---")
    top4 = [int(top_idx[i]) for i in range(4)]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    PartialDependenceDisplay.from_estimator(
        gb, X_test[:1000], features=top4, feature_names=feat,
        kind="both", subsample=50, ax=axes.flatten(),
        ice_lines_kw={"color": "steelblue", "alpha": 0.08, "linewidth": 0.5},
        pd_line_kw={"color": "red", "linewidth": 2},
    )
    plt.suptitle("PDP + ICE: Top 4 Features for UC (GB)", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "uc_pdp_top4.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved: uc_pdp_top4.png")

    # ===== 5. 手法比較 =====
    print("\n--- Method Comparison ---")
    from scipy.stats import spearmanr

    shap_norm = mean_shap / mean_shap.max()
    perm_norm = np.clip(perm.importances_mean, 0, None)
    perm_norm = perm_norm / (perm_norm.max() + 1e-10)
    tree_norm = rf.feature_importances_ / rf.feature_importances_.max()
    lime_arr = np.array([lime_imp.get(fn, 0) for fn in feat])
    lime_norm = lime_arr / (lime_arr.max() + 1e-10)

    methods = {"SHAP": shap_norm, "LIME": lime_norm, "Permutation": perm_norm, "Tree(RF)": tree_norm}

    # Correlation matrix
    names_m = list(methods.keys())
    corr = np.zeros((len(names_m), len(names_m)))
    for i, m1 in enumerate(names_m):
        for j, m2 in enumerate(names_m):
            corr[i, j], _ = spearmanr(
                np.argsort(methods[m1])[::-1],
                np.argsort(methods[m2])[::-1]
            )

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(names_m))); ax.set_yticks(range(len(names_m)))
    ax.set_xticklabels(names_m, rotation=45, ha="right")
    ax.set_yticklabels(names_m)
    for i in range(len(names_m)):
        for j in range(len(names_m)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center", fontsize=12, fontweight="bold")
    plt.colorbar(im, label="Spearman Correlation")
    ax.set_title("XAI Method Correlation: UC Problem")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "uc_method_correlation.png"), dpi=150)
    plt.close()
    print("  saved: uc_method_correlation.png")

    # Bar comparison
    fig, ax = plt.subplots(figsize=(16, 10))
    top_shap = np.argsort(shap_norm)[::-1][:12]
    x = np.arange(12)
    width = 0.2
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    for i, (name, imp) in enumerate(methods.items()):
        ax.bar(x + i * width, imp[top_shap], width, label=name, color=colors[i], alpha=0.85)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([feat[i] for i in top_shap], rotation=45, ha="right")
    ax.set_ylabel("Normalized Importance")
    ax.set_title("XAI Method Comparison: UC Problem (Top 12 by SHAP)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "uc_method_comparison.png"), dpi=150)
    plt.close()
    print("  saved: uc_method_comparison.png")

    print("\n  Spearman Correlation:")
    print(f"    {'':>12s}" + "".join(f"{m:>12s}" for m in names_m))
    for i, m1 in enumerate(names_m):
        row = f"    {m1:>12s}"
        for j in range(len(names_m)):
            row += f"{corr[i,j]:12.3f}"
        print(row)


if __name__ == "__main__":
    main()
