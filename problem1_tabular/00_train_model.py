"""
Problem 1: 表形式データの分類モデル学習
========================================
データセット: sklearn Breast Cancer (乳がん診断)
モデル: RandomForest, GradientBoosting

30個の特徴量 → 良性(benign) / 悪性(malignant) の2値分類
"""

import pickle
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score
import os

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main():
    # データ読み込み
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = data.feature_names
    target_names = data.target_names

    print(f"データセット: Breast Cancer Wisconsin")
    print(f"サンプル数: {X.shape[0]}, 特徴量数: {X.shape[1]}")
    print(f"クラス: {target_names}")
    print(f"クラス分布: {dict(zip(target_names, np.bincount(y)))}")
    print()

    # Train/Test分割
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- RandomForest ---
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    print("=== RandomForest ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
    print(classification_report(y_test, y_pred_rf, target_names=target_names))

    # --- GradientBoosting ---
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    print("=== GradientBoosting ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_gb):.4f}")
    print(classification_report(y_test, y_pred_gb, target_names=target_names))

    # モデルとデータを保存
    artifacts = {
        "rf": rf,
        "gb": gb,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "target_names": target_names,
        "data": data,
    }
    with open(os.path.join(RESULTS_DIR, "artifacts.pkl"), "wb") as f:
        pickle.dump(artifacts, f)

    print(f"モデルとデータを {RESULTS_DIR}/artifacts.pkl に保存しました。")


if __name__ == "__main__":
    main()
