"""
Case 1: 発電機起動停止計画 (Unit Commitment) のデータ生成とモデル学習
=====================================================================

系統構成:
  - 火力(石炭) × 3基: 大容量・低燃料費・起動遅い
  - 火力(LNG)  × 3基: 中容量・中燃料費・起動中速
  - ガスタービン × 2基: 小容量・高燃料費・起動速い（ピーク対応）
  - 揚水       × 2基: 中容量・起動速い（調整力）

UC判断の模擬:
  メリットオーダー + 制約条件 (min up/down, ramp, reserve) を考慮した
  ルールベース最適化でラベル生成 → MLモデルで学習 → XAIで分析
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
np.random.seed(42)

# ========== 発電機パラメータ ==========
GENERATORS = pd.DataFrame({
    "name":        ["Coal1","Coal2","Coal3","LNG1","LNG2","LNG3","GT1","GT2","Pump1","Pump2"],
    "type":        ["coal","coal","coal","lng","lng","lng","gt","gt","pump","pump"],
    "capacity_mw": [600, 500, 500, 400, 350, 300, 150, 100, 300, 200],
    "min_output":  [250, 200, 200, 120, 100, 90, 30, 20, 0, 0],
    "fuel_cost":   [4.5, 4.8, 5.0, 7.0, 7.5, 8.0, 12.0, 13.0, 0, 0],  # 円/kWh
    "startup_cost":[5000,4500,4500,2000,1800,1500,300,200,100,80],  # 万円
    "ramp_rate":   [5, 5, 5, 15, 15, 15, 50, 50, 40, 40],  # MW/min
    "min_up_h":    [8, 8, 8, 4, 4, 4, 1, 1, 1, 1],
    "min_down_h":  [6, 6, 6, 3, 3, 3, 1, 1, 1, 1],
})
N_GEN = len(GENERATORS)


def generate_demand_profile(n_days=365):
    """年間の需要プロファイル生成 (30分刻み → 簡易化して1時間)"""
    hours = np.arange(24)
    # 典型日負荷曲線 (pu)
    base_curve = np.array([
        0.60, 0.55, 0.52, 0.50, 0.50, 0.52,  # 0-5時
        0.58, 0.70, 0.82, 0.90, 0.92, 0.93,  # 6-11時
        0.88, 0.85, 0.87, 0.90, 0.95, 1.00,  # 12-17時
        0.97, 0.92, 0.85, 0.78, 0.70, 0.63,  # 18-23時
    ])
    records = []
    for day in range(n_days):
        # 季節変動
        month = (day // 30) % 12 + 1
        if month in [7, 8]:
            seasonal = 1.15  # 夏ピーク
        elif month in [1, 2, 12]:
            seasonal = 1.05  # 冬
        else:
            seasonal = 0.95

        peak_demand = 2800 * seasonal + np.random.normal(0, 100)  # MW

        # 再エネ出力
        solar_peak = np.random.uniform(200, 800)  # MW
        solar = np.array([max(0, solar_peak * np.sin(np.pi * (h - 6) / 12))
                         if 6 <= h <= 18 else 0 for h in hours])
        solar *= np.random.uniform(0.3, 1.0)  # 天候変動
        wind = np.random.uniform(50, 400) * (1 + 0.3 * np.sin(2 * np.pi * day / 365))
        wind_profile = wind + np.random.normal(0, wind * 0.2, 24)
        wind_profile = np.clip(wind_profile, 0, None)

        for h in hours:
            net_demand = peak_demand * base_curve[h] - solar[h] - wind_profile[h]
            records.append({
                "day": day, "hour": h, "month": month,
                "demand_gross": peak_demand * base_curve[h],
                "solar_output": solar[h],
                "wind_output": wind_profile[h],
                "net_demand": max(net_demand, 500),
                "peak_demand": peak_demand,
                "solar_capacity": solar_peak,
                "wind_capacity": wind,
            })
    return pd.DataFrame(records)


def solve_uc_rule(net_demand, hour, prev_status, reserve_req=300):
    """ルールベースUC: メリットオーダー + 制約条件"""
    # メリットオーダーで起動
    order = GENERATORS.sort_values("fuel_cost").index.tolist()
    status = np.zeros(N_GEN, dtype=int)
    capacity_online = 0.0

    target = net_demand + reserve_req  # 予備力込み

    for idx in order:
        gen = GENERATORS.iloc[idx]
        # 揚水は需要が低い時間帯 or ピーク時間帯
        if gen["type"] == "pump":
            if hour in [0,1,2,3,4,5] or (net_demand > 2200):
                status[idx] = 1
                capacity_online += gen["capacity_mw"]
            continue

        # min_up_time制約: 前時刻ONなら継続
        if prev_status[idx] == 1:
            status[idx] = 1
            capacity_online += gen["capacity_mw"]
            continue

        # 容量不足なら起動
        if capacity_online < target:
            status[idx] = 1
            capacity_online += gen["capacity_mw"]

    # GTは高需要時のみ
    for idx in range(N_GEN):
        if GENERATORS.iloc[idx]["type"] == "gt" and net_demand < 1800:
            if prev_status[idx] == 0:
                status[idx] = 0

    return status


def build_dataset(demand_df):
    """各発電機のUC判断用データセットを構築"""
    all_records = []
    prev_status = np.ones(N_GEN, dtype=int)  # 初期: 全機起動

    for _, row in demand_df.iterrows():
        status = solve_uc_rule(row["net_demand"], row["hour"], prev_status)

        for g in range(N_GEN):
            gen = GENERATORS.iloc[g]
            rec = {
                # システム状態
                "net_demand": row["net_demand"],
                "demand_gross": row["demand_gross"],
                "solar_output": row["solar_output"],
                "wind_output": row["wind_output"],
                "hour": row["hour"],
                "month": row["month"],
                "renewable_ratio": (row["solar_output"] + row["wind_output"])
                                   / max(row["demand_gross"], 1),
                # 発電機特性
                "capacity_mw": gen["capacity_mw"],
                "min_output": gen["min_output"],
                "fuel_cost": gen["fuel_cost"],
                "startup_cost": gen["startup_cost"],
                "ramp_rate": gen["ramp_rate"],
                "min_up_h": gen["min_up_h"],
                "min_down_h": gen["min_down_h"],
                # 発電機種別 (encoded)
                "is_coal": 1 if gen["type"] == "coal" else 0,
                "is_lng": 1 if gen["type"] == "lng" else 0,
                "is_gt": 1 if gen["type"] == "gt" else 0,
                "is_pump": 1 if gen["type"] == "pump" else 0,
                # 状態
                "prev_status": prev_status[g],
                # ターゲット
                "commitment": status[g],
            }
            all_records.append(rec)

        prev_status = status.copy()

    return pd.DataFrame(all_records)


def main():
    print("=" * 60)
    print("Case 1: Unit Commitment - データ生成とモデル学習")
    print("=" * 60)

    # データ生成
    print("\n--- 需要プロファイル生成 (365日 × 24時間) ---")
    demand_df = generate_demand_profile(365)
    print(f"  需要データ: {len(demand_df)} レコード")

    print("\n--- UCデータセット構築 ---")
    uc_df = build_dataset(demand_df)
    print(f"  UCデータ: {len(uc_df)} レコード ({len(demand_df)}時刻 × {N_GEN}機)")
    print(f"  起動率: {uc_df['commitment'].mean():.3f}")

    # 特徴量とターゲット
    feature_cols = [c for c in uc_df.columns if c != "commitment"]
    X = uc_df[feature_cols].values
    y = uc_df["commitment"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- RandomForest ---
    print("\n--- RandomForest 学習 ---")
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    print(f"  Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
    print(classification_report(y_test, y_pred_rf, target_names=["Stop","Commit"]))

    # --- GradientBoosting ---
    print("--- GradientBoosting 学習 ---")
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=6, random_state=42)
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    print(f"  Accuracy: {accuracy_score(y_test, y_pred_gb):.4f}")
    print(classification_report(y_test, y_pred_gb, target_names=["Stop","Commit"]))

    # 保存
    artifacts = {
        "rf": rf, "gb": gb,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "feature_names": feature_cols,
        "uc_df": uc_df,
        "generators": GENERATORS,
    }
    path = os.path.join(RESULTS_DIR, "uc_artifacts.pkl")
    with open(path, "wb") as f:
        pickle.dump(artifacts, f)
    print(f"\n保存: {path}")


if __name__ == "__main__":
    main()
