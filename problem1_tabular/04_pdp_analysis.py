"""
XAI手法 4: Partial Dependence Plot (PDP) & Individual Conditional Expectation (ICE)
======================================================================================
特徴量の値を変化させたときの予測値の平均的な変化を可視化する。

PDP: 全サンプルの平均（グローバルな傾向）
ICE: 個別サンプルの応答（個別の傾向）

特徴:
- 特徴量と予測の因果的関係を示唆
- 非線形な関係も捉えられる
- 特徴量間の相互作用は2D PDPで部分的に可視化可能
"""

import pickle
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False
from sklearn.inspection import PartialDependenceDisplay

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    with open(os.path.join(RESULTS_DIR, "artifacts.pkl"), "rb") as f:
        art = pickle.load(f)

    gb = art["gb"]  # GBはPDPと相性が良い
    X_test = art["X_test"]
    feature_names = list(art["feature_names"])

    print("=" * 60)
    print("Partial Dependence Plot (PDP) & ICE Analysis")
    print("=" * 60)

    # 重要な特徴量を特定 (tree feature importanceで上位を選出)
    importances = gb.feature_importances_
    top_indices = np.argsort(importances)[::-1][:6]
    top_features = [feature_names[i] for i in top_indices]
    print(f"分析対象の特徴量 (Top 6): {top_features}")

    # --- 1. 1D PDP + ICE (上位6特徴量) ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    display = PartialDependenceDisplay.from_estimator(
        gb,
        X_test,
        features=top_indices.tolist(),
        feature_names=feature_names,
        kind="both",  # PDP + ICE
        subsample=50,
        n_jobs=-1,
        ax=axes,
        ice_lines_kw={"color": "steelblue", "alpha": 0.1, "linewidth": 0.5},
        pd_line_kw={"color": "red", "linewidth": 2},
    )
    fig.suptitle("Partial Dependence + ICE (GradientBoosting)", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "pdp_ice_top6.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("保存: pdp_ice_top6.png")

    # --- 2. 2D PDP (上位2特徴量の交互作用) ---
    top2 = (int(top_indices[0]), int(top_indices[1]))
    fig, ax = plt.subplots(figsize=(10, 8))
    display_2d = PartialDependenceDisplay.from_estimator(
        gb,
        X_test,
        features=[top2],
        feature_names=feature_names,
        kind="average",
        ax=ax,
    )
    ax.set_title(
        f"2D PDP: {feature_names[top2[0]]} × {feature_names[top2[1]]}",
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "pdp_2d_interaction.png"), dpi=150)
    plt.close()
    print("保存: pdp_2d_interaction.png")

    # --- 3. Tree-based Feature Importance (比較用) ---
    fig, ax = plt.subplots(figsize=(12, 8))
    sorted_idx = np.argsort(importances)
    top_n = 15
    idx = sorted_idx[-top_n:]
    ax.barh(
        [feature_names[i] for i in idx],
        importances[idx],
        color="forestgreen",
        alpha=0.8,
    )
    ax.set_xlabel("Feature Importance (Gini / Split)", fontsize=12)
    ax.set_title("GradientBoosting Built-in Feature Importance", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "tree_feature_importance.png"), dpi=150)
    plt.close()
    print("保存: tree_feature_importance.png")

    # --- 統計情報 ---
    print("\n--- GradientBoosting Feature Importance Top 10 ---")
    for rank, idx in enumerate(np.argsort(importances)[::-1][:10], 1):
        print(f"  {rank:2d}. {feature_names[idx]:30s}  {importances[idx]:.4f}")


if __name__ == "__main__":
    main()
