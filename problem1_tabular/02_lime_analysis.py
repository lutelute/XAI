"""
XAI手法 2: LIME (Local Interpretable Model-agnostic Explanations)
==================================================================
入力の周辺で摂動サンプルを生成し、局所的に線形モデルで近似することで
個別予測を説明する。

特徴:
- モデル非依存（どんなブラックボックスにも適用可能）
- 局所的な説明（個々の予測に対する説明）
- 直感的に理解しやすい（線形近似）
"""

import pickle
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False
from lime.lime_tabular import LimeTabularExplainer

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    with open(os.path.join(RESULTS_DIR, "artifacts.pkl"), "rb") as f:
        art = pickle.load(f)

    rf = art["rf"]
    X_train = art["X_train"]
    X_test = art["X_test"]
    y_test = art["y_test"]
    feature_names = art["feature_names"]
    target_names = art["target_names"]

    print("=" * 60)
    print("LIME Analysis")
    print("=" * 60)

    # LIME Explainer作成
    explainer = LimeTabularExplainer(
        X_train,
        feature_names=list(feature_names),
        class_names=list(target_names),
        discretize_continuous=True,
        random_state=42,
    )

    # --- 1. 個別予測の説明 (複数サンプル) ---
    sample_indices = [0, 10, 50]
    for i, idx in enumerate(sample_indices):
        exp = explainer.explain_instance(
            X_test[idx],
            rf.predict_proba,
            num_features=10,
            num_samples=1000,
        )

        pred = rf.predict(X_test[idx : idx + 1])[0]
        prob = rf.predict_proba(X_test[idx : idx + 1])[0]

        print(f"\nサンプル {idx}:")
        print(f"  真のラベル: {target_names[y_test[idx]]}")
        print(f"  予測: {target_names[pred]} (確率: {prob})")
        print(f"  LIME説明 (top features):")
        for feat, weight in exp.as_list()[:5]:
            direction = "+" if weight > 0 else ""
            print(f"    {feat:45s} → {direction}{weight:.4f}")

        # HTML保存
        fig = exp.as_pyplot_figure()
        fig.set_size_inches(12, 6)
        plt.title(f"LIME Explanation - Sample {idx} (True: {target_names[y_test[idx]]})", fontsize=13)
        plt.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"lime_sample_{idx}.png"), dpi=150)
        plt.close(fig)
        print(f"  保存: lime_sample_{idx}.png")

    # --- 2. 複数サンプルの集約（グローバル近似） ---
    print("\n--- LIME グローバル近似 (100サンプル集約) ---")
    n_samples = min(100, len(X_test))
    feature_weights = {fn: [] for fn in feature_names}

    for idx in range(n_samples):
        exp = explainer.explain_instance(
            X_test[idx],
            rf.predict_proba,
            num_features=len(feature_names),
            num_samples=500,
        )
        weight_map = exp.as_map()
        # class 1のweightを取得
        if 1 in weight_map:
            for feat_idx, weight in weight_map[1]:
                feature_weights[feature_names[feat_idx]].append(abs(weight))

    # 平均絶対重みで集約
    avg_importance = {}
    for fn in feature_names:
        if feature_weights[fn]:
            avg_importance[fn] = np.mean(feature_weights[fn])
        else:
            avg_importance[fn] = 0.0

    sorted_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)

    print("  特徴量重要度 Top 10 (mean |LIME weight|):")
    for rank, (fn, imp) in enumerate(sorted_features[:10], 1):
        print(f"  {rank:2d}. {fn:30s}  {imp:.4f}")

    # --- 3. グローバル重要度バープロット ---
    top_n = 15
    fig, ax = plt.subplots(figsize=(12, 8))
    names = [x[0] for x in sorted_features[:top_n]][::-1]
    values = [x[1] for x in sorted_features[:top_n]][::-1]
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
    ax.barh(names, values, color=colors)
    ax.set_xlabel("Mean |LIME Weight| (100 samples)", fontsize=12)
    ax.set_title("LIME Global Feature Importance (Aggregated)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "lime_global_importance.png"), dpi=150)
    plt.close()
    print("\n保存: lime_global_importance.png")

    # --- 4. SHAPとの比較用に順位を保存 ---
    with open(os.path.join(RESULTS_DIR, "lime_ranking.txt"), "w") as f:
        for rank, (fn, imp) in enumerate(sorted_features, 1):
            f.write(f"{rank}\t{fn}\t{imp:.6f}\n")
    print("保存: lime_ranking.txt")


if __name__ == "__main__":
    main()
