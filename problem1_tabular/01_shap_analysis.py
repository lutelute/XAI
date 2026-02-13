"""
XAI手法 1: SHAP (SHapley Additive exPlanations)
=================================================
Shapley値に基づく特徴量寄与度の算出。
ゲーム理論を基盤とし、各特徴量の予測への貢献を公平に分配する。

特徴:
- 理論的に一貫性のある特徴量重要度
- グローバル説明とローカル説明の両方を提供
- モデル非依存（KernelSHAP）とモデル固有（TreeSHAP）の両方をサポート
"""

import pickle
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False
import shap

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    # モデル・データ読み込み
    with open(os.path.join(RESULTS_DIR, "artifacts.pkl"), "rb") as f:
        art = pickle.load(f)

    rf = art["rf"]
    X_test = art["X_test"]
    feature_names = art["feature_names"]

    print("=" * 60)
    print("SHAP Analysis (TreeSHAP for RandomForest)")
    print("=" * 60)

    # --- TreeSHAP Explainer ---
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_test)

    # shap_values の形状を確認して適切に処理
    if isinstance(shap_values, list):
        sv = shap_values[1]  # class 1 (benign)
    else:
        sv = shap_values
    # 3D (n_samples, n_features, n_classes) → class1のみ取得
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    print(f"SHAP values shape: {sv.shape}, features: {len(feature_names)}")

    # --- 1. Summary Plot (Beeswarm) ---
    plt.figure(figsize=(12, 8))
    shap.summary_plot(sv, X_test, feature_names=feature_names, show=False)
    plt.title("SHAP Summary Plot (Beeswarm) - Benign Class", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "shap_summary_beeswarm.png"), dpi=150)
    plt.close()
    print("保存: shap_summary_beeswarm.png")

    # --- 2. Summary Plot (Bar) ---
    plt.figure(figsize=(12, 8))
    shap.summary_plot(sv, X_test, feature_names=feature_names, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance (Mean |SHAP|)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "shap_summary_bar.png"), dpi=150)
    plt.close()
    print("保存: shap_summary_bar.png")

    # --- 3. Individual Prediction Explanation (Waterfall / Force) ---
    sample_idx = 0
    print(f"\nサンプル {sample_idx} の個別説明:")
    print(f"  真のラベル: {art['target_names'][art['y_test'][sample_idx]]}")
    print(f"  予測ラベル: {art['target_names'][rf.predict(X_test[sample_idx:sample_idx+1])[0]]}")
    print(f"  予測確率: {rf.predict_proba(X_test[sample_idx:sample_idx+1])[0]}")

    # Waterfall plot
    plt.figure(figsize=(12, 8))
    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = base_val[1]
    # sv[sample_idx] が2D (n_features, n_classes) の場合はclass1列を取る
    sv_single = sv[sample_idx]
    if sv_single.ndim > 1:
        sv_single = sv_single[:, 1] if sv_single.shape[1] > 1 else sv_single[:, 0]
    exp = shap.Explanation(
        values=sv_single,
        base_values=float(base_val),
        data=X_test[sample_idx],
        feature_names=list(feature_names),
    )
    shap.plots.waterfall(exp, show=False)
    plt.title(f"SHAP Waterfall - Sample {sample_idx}", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "shap_waterfall_sample0.png"), dpi=150)
    plt.close()
    print("保存: shap_waterfall_sample0.png")

    # --- 4. Dependence Plot (top feature) ---
    mean_abs_shap = np.mean(np.abs(sv), axis=0)
    top_feature_idx = np.argmax(mean_abs_shap)
    top_feature = feature_names[top_feature_idx]
    print(f"\n最も重要な特徴量: {top_feature} (mean |SHAP| = {mean_abs_shap[top_feature_idx]:.4f})")

    plt.figure(figsize=(10, 6))
    shap.dependence_plot(top_feature_idx, sv, X_test, feature_names=feature_names, show=False)
    plt.title(f"SHAP Dependence Plot: {top_feature}", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "shap_dependence_top.png"), dpi=150)
    plt.close()
    print("保存: shap_dependence_top.png")

    # --- 統計サマリー ---
    print("\n--- 特徴量重要度 Top 10 (mean |SHAP|) ---")
    sorted_idx = np.argsort(mean_abs_shap)[::-1]
    for rank, idx in enumerate(sorted_idx[:10], 1):
        print(f"  {rank:2d}. {feature_names[idx]:30s}  {mean_abs_shap[idx]:.4f}")


if __name__ == "__main__":
    main()
