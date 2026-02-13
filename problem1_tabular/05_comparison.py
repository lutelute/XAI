"""
手法比較: 全XAI手法の特徴量ランキング比較
===========================================
SHAP, LIME, Permutation Importance, Tree Feature Importance を
同じ問題・モデルで比較し、手法間の一致度を検証する。
"""

import pickle
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False
from sklearn.inspection import permutation_importance
import shap

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    with open(os.path.join(RESULTS_DIR, "artifacts.pkl"), "rb") as f:
        art = pickle.load(f)

    rf = art["rf"]
    gb = art["gb"]
    X_test = art["X_test"]
    y_test = art["y_test"]
    feature_names = list(art["feature_names"])
    n_features = len(feature_names)

    print("=" * 60)
    print("XAI手法比較分析")
    print("=" * 60)

    # --- 1. 各手法の重要度を取得 ---

    # (a) SHAP (RF)
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values
    # 3D (n_samples, n_features, n_classes) → class1
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    shap_imp = np.mean(np.abs(sv), axis=0)
    shap_imp /= shap_imp.max()  # 正規化

    # (b) Permutation Importance (RF)
    perm = permutation_importance(rf, X_test, y_test, n_repeats=30, random_state=42)
    perm_imp = perm.importances_mean.copy()
    perm_imp = np.clip(perm_imp, 0, None)
    if perm_imp.max() > 0:
        perm_imp /= perm_imp.max()

    # (c) Tree Feature Importance (RF)
    tree_imp_rf = rf.feature_importances_.copy()
    tree_imp_rf /= tree_imp_rf.max()

    # (d) Tree Feature Importance (GB)
    tree_imp_gb = gb.feature_importances_.copy()
    tree_imp_gb /= tree_imp_gb.max()

    # (e) LIME (from saved file)
    lime_imp = np.zeros(n_features)
    lime_file = os.path.join(RESULTS_DIR, "lime_ranking.txt")
    if os.path.exists(lime_file):
        with open(lime_file) as f:
            for line in f:
                parts = line.strip().split("\t")
                fname = parts[1]
                val = float(parts[2])
                if fname in feature_names:
                    lime_imp[feature_names.index(fname)] = val
        if lime_imp.max() > 0:
            lime_imp /= lime_imp.max()

    # --- 2. ランキング算出 ---
    methods = {
        "SHAP": shap_imp,
        "LIME": lime_imp,
        "Permutation": perm_imp,
        "Tree (RF)": tree_imp_rf,
        "Tree (GB)": tree_imp_gb,
    }

    rankings = {}
    for name, imp in methods.items():
        rank = np.zeros(n_features, dtype=int)
        sorted_idx = np.argsort(imp)[::-1]
        for r, idx in enumerate(sorted_idx):
            rank[idx] = r + 1
        rankings[name] = rank

    # --- 3. Top 10 比較テーブル ---
    print("\n--- 特徴量ランキング比較 (Top 10 by SHAP) ---")
    shap_top10 = np.argsort(shap_imp)[::-1][:10]
    header = f"{'Feature':30s}" + "".join(f"{m:>12s}" for m in methods.keys())
    print(header)
    print("-" * len(header))
    for idx in shap_top10:
        row = f"{feature_names[int(idx)]:30s}"
        for name in methods.keys():
            row += f"{rankings[name][int(idx)]:12d}"
        print(row)

    # --- 4. ランキング相関 (Spearman) ---
    from scipy.stats import spearmanr

    print("\n--- Spearman ランキング相関 ---")
    method_names = list(methods.keys())
    corr_matrix = np.zeros((len(method_names), len(method_names)))
    for i, m1 in enumerate(method_names):
        for j, m2 in enumerate(method_names):
            corr, _ = spearmanr(rankings[m1], rankings[m2])
            corr_matrix[i, j] = corr

    # 相関行列の表示
    print(f"{'':>12s}" + "".join(f"{m:>12s}" for m in method_names))
    for i, m1 in enumerate(method_names):
        row = f"{m1:>12s}"
        for j in range(len(method_names)):
            row += f"{corr_matrix[i, j]:12.3f}"
        print(row)

    # --- 5. 可視化: 正規化重要度の比較 ---
    fig, ax = plt.subplots(figsize=(16, 10))
    shap_order = np.argsort(shap_imp)[::-1][:15]
    x = np.arange(15)
    width = 0.15
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]

    for i, (name, imp) in enumerate(methods.items()):
        ax.bar(x + i * width, imp[shap_order], width, label=name, color=colors[i], alpha=0.85)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels([feature_names[i] for i in shap_order], rotation=45, ha="right")
    ax.set_ylabel("Normalized Importance", fontsize=12)
    ax.set_title("XAI手法比較: 正規化特徴量重要度 (Top 15)", fontsize=14)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "comparison_bar.png"), dpi=150)
    plt.close()
    print("\n保存: comparison_bar.png")

    # --- 6. 相関行列ヒートマップ ---
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr_matrix, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(method_names)))
    ax.set_yticks(range(len(method_names)))
    ax.set_xticklabels(method_names, rotation=45, ha="right")
    ax.set_yticklabels(method_names)
    for i in range(len(method_names)):
        for j in range(len(method_names)):
            ax.text(j, i, f"{corr_matrix[i, j]:.2f}", ha="center", va="center",
                    fontsize=12, fontweight="bold")
    plt.colorbar(im, label="Spearman Correlation")
    ax.set_title("XAI手法間のランキング相関 (Spearman)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "comparison_correlation.png"), dpi=150)
    plt.close()
    print("保存: comparison_correlation.png")


if __name__ == "__main__":
    main()
