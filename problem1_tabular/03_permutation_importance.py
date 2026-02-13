"""
XAI手法 3: Permutation Importance
====================================
特徴量の値をランダムにシャッフルし、モデル性能の低下量で重要度を測る。

特徴:
- モデル非依存
- グローバルな特徴量重要度
- 特徴量間の相互作用を間接的に反映
- 相関した特徴量では過小評価の可能性あり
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

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    with open(os.path.join(RESULTS_DIR, "artifacts.pkl"), "rb") as f:
        art = pickle.load(f)

    rf = art["rf"]
    gb = art["gb"]
    X_test = art["X_test"]
    y_test = art["y_test"]
    feature_names = art["feature_names"]

    print("=" * 60)
    print("Permutation Importance Analysis")
    print("=" * 60)

    # --- 1. RandomForest Permutation Importance ---
    print("\n--- RandomForest ---")
    perm_rf = permutation_importance(
        rf, X_test, y_test, n_repeats=30, random_state=42, scoring="accuracy"
    )

    sorted_idx_rf = perm_rf.importances_mean.argsort()[::-1]
    print("特徴量重要度 Top 10:")
    for rank, idx in enumerate(sorted_idx_rf[:10], 1):
        mean = perm_rf.importances_mean[idx]
        std = perm_rf.importances_std[idx]
        print(f"  {rank:2d}. {feature_names[idx]:30s}  {mean:.4f} ± {std:.4f}")

    # --- 2. GradientBoosting Permutation Importance ---
    print("\n--- GradientBoosting ---")
    perm_gb = permutation_importance(
        gb, X_test, y_test, n_repeats=30, random_state=42, scoring="accuracy"
    )

    sorted_idx_gb = perm_gb.importances_mean.argsort()[::-1]
    print("特徴量重要度 Top 10:")
    for rank, idx in enumerate(sorted_idx_gb[:10], 1):
        mean = perm_gb.importances_mean[idx]
        std = perm_gb.importances_std[idx]
        print(f"  {rank:2d}. {feature_names[idx]:30s}  {mean:.4f} ± {std:.4f}")

    # --- 3. 比較プロット ---
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # RF
    top_n = 15
    idx_rf = sorted_idx_rf[:top_n][::-1]
    axes[0].barh(
        [feature_names[i] for i in idx_rf],
        perm_rf.importances_mean[idx_rf],
        xerr=perm_rf.importances_std[idx_rf],
        color="steelblue",
        alpha=0.8,
    )
    axes[0].set_xlabel("Mean Accuracy Decrease", fontsize=12)
    axes[0].set_title("Permutation Importance - RandomForest", fontsize=14)

    # GB
    idx_gb = sorted_idx_gb[:top_n][::-1]
    axes[1].barh(
        [feature_names[i] for i in idx_gb],
        perm_gb.importances_mean[idx_gb],
        xerr=perm_gb.importances_std[idx_gb],
        color="coral",
        alpha=0.8,
    )
    axes[1].set_xlabel("Mean Accuracy Decrease", fontsize=12)
    axes[1].set_title("Permutation Importance - GradientBoosting", fontsize=14)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "permutation_importance.png"), dpi=150)
    plt.close()
    print("\n保存: permutation_importance.png")

    # --- 4. Box Plot (分布の可視化) ---
    fig, ax = plt.subplots(figsize=(14, 8))
    top_idx = sorted_idx_rf[:10][::-1]
    box_data = [perm_rf.importances[i] for i in top_idx]
    bp = ax.boxplot(box_data, vert=False, labels=[feature_names[i] for i in top_idx],
                    patch_artist=True)
    for patch, color in zip(bp["boxes"], plt.cm.Blues(np.linspace(0.3, 0.9, 10))):
        patch.set_facecolor(color)
    ax.set_xlabel("Accuracy Decrease", fontsize=12)
    ax.set_title("Permutation Importance Distribution (RF, 30 repeats)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "permutation_importance_boxplot.png"), dpi=150)
    plt.close()
    print("保存: permutation_importance_boxplot.png")


if __name__ == "__main__":
    main()
