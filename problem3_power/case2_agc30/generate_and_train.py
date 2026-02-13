"""
Case 2: AGC30モデル - 調整力必要量の予測とXAI分析
===================================================

AGC (Automatic Generation Control) の30分断面モデル:
  系統の周波数維持のために必要な調整力 (MW) を予測する。

調整力の構成:
  - GF (Governor Free): 数秒〜数十秒の周波数応動
  - LFC (Load Frequency Control): 数十秒〜数分の自動制御
  - EDC (Economic Dispatch Control): 数分〜30分の経済負荷配分

本モデルでは LFC + EDC 相当の「30分必要調整力」を回帰で予測する。

必要調整力を決める主要因:
  1. 需要変動の大きさ（需要の時間変化率）
  2. 再エネ出力の予測誤差（特に太陽光の急変）
  3. 系統慣性の低下（同期発電機の減少）
  4. 連系線の潮流変動
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
np.random.seed(42)


def generate_agc30_dataset(n_days=365):
    """AGC30断面データの生成"""
    records = []
    slots_per_day = 48  # 30分刻み

    for day in range(n_days):
        month = (day // 30) % 12 + 1
        season = {1:0, 2:0, 3:1, 4:1, 5:1, 6:2, 7:2, 8:2, 9:3, 10:3, 11:3, 12:0}[month]
        # 0=冬, 1=春, 2=夏, 3=秋

        # 日ごとの基本パラメータ
        base_demand = np.random.normal(28000, 3000)  # MW (大規模系統)
        if month in [7, 8]:
            base_demand *= 1.15
        elif month in [1, 2]:
            base_demand *= 1.08

        solar_installed = np.random.uniform(5000, 15000)  # MW
        wind_installed = np.random.uniform(2000, 6000)  # MW
        temperature = {0:5, 1:15, 2:30, 3:18}[season] + np.random.normal(0, 5)

        for slot in range(slots_per_day):
            hour = slot / 2.0
            hour_int = int(hour)

            # 需要パターン
            demand_curve = 0.6 + 0.4 * np.sin(np.pi * (hour - 4) / 14) if 4 <= hour <= 18 else 0.6
            demand = base_demand * demand_curve * (1 + np.random.normal(0, 0.02))

            # 需要変化率 (MW/30min)
            demand_ramp = base_demand * 0.4 * np.pi / 14 * np.cos(np.pi * (hour - 4) / 14) / 2
            demand_ramp *= (1 + np.random.normal(0, 0.3))

            # 太陽光
            if 5 <= hour <= 19:
                solar_cf = max(0, np.sin(np.pi * (hour - 5) / 14))
                solar_cf *= np.random.uniform(0.2, 1.0)  # 天候
            else:
                solar_cf = 0
            solar_output = solar_installed * solar_cf
            solar_forecast_error = solar_installed * np.random.normal(0, 0.08) * solar_cf

            # 太陽光の急変（雲の通過）
            solar_ramp = 0
            if 8 <= hour <= 16 and np.random.random() < 0.15:
                solar_ramp = solar_installed * np.random.uniform(0.1, 0.4) * np.random.choice([-1, 1])

            # 風力
            wind_cf = np.random.beta(2, 5) * 0.8 + 0.05
            wind_output = wind_installed * wind_cf
            wind_forecast_error = wind_installed * np.random.normal(0, 0.12) * wind_cf
            wind_ramp = wind_installed * np.random.normal(0, 0.03)

            # 再エネ比率
            renewable_ratio = (solar_output + wind_output) / max(demand, 1)

            # ネット需要
            net_demand = demand - solar_output - wind_output

            # 同期発電機容量（系統慣性の代理変数）
            thermal_online = max(net_demand * 1.1, 10000)
            inertia_constant = thermal_online / base_demand  # pu

            # 連系線潮流
            interconnection_flow = np.random.normal(0, 500)  # MW (正=受電)
            interconnection_limit = 5000  # MW

            # === 必要調整力の算出 (模擬) ===
            # 基本成分: 需要変動対応
            reg_demand = abs(demand_ramp) * 0.15 + np.random.normal(0, 30)

            # 太陽光変動対応
            reg_solar = abs(solar_forecast_error) * 0.5 + abs(solar_ramp) * 0.3

            # 風力変動対応
            reg_wind = abs(wind_forecast_error) * 0.4 + abs(wind_ramp) * 0.5

            # 慣性低下による増加
            inertia_factor = max(1.0, 1.5 - inertia_constant)
            reg_inertia = (reg_solar + reg_wind) * (inertia_factor - 1)

            # 連系線制約
            reg_interconnection = max(0, (abs(interconnection_flow) / interconnection_limit - 0.7) * 200)

            # 合計
            required_regulation = (reg_demand + reg_solar + reg_wind
                                   + reg_inertia + reg_interconnection)
            required_regulation = max(required_regulation, 50)  # 最低50MW
            required_regulation += np.random.normal(0, 20)  # ノイズ
            required_regulation = max(required_regulation, 30)

            records.append({
                "day": day, "slot": slot, "hour": hour,
                "month": month, "season": season,
                # 需要
                "demand": demand,
                "demand_ramp": demand_ramp,
                "net_demand": net_demand,
                # 太陽光
                "solar_installed": solar_installed,
                "solar_output": solar_output,
                "solar_forecast_error": abs(solar_forecast_error),
                "solar_ramp": abs(solar_ramp),
                # 風力
                "wind_installed": wind_installed,
                "wind_output": wind_output,
                "wind_forecast_error": abs(wind_forecast_error),
                "wind_ramp": abs(wind_ramp),
                # 再エネ
                "renewable_ratio": renewable_ratio,
                "renewable_total": solar_output + wind_output,
                # 系統状態
                "thermal_online": thermal_online,
                "inertia_constant": inertia_constant,
                "interconnection_flow": interconnection_flow,
                "temperature": temperature,
                # ターゲット
                "required_regulation": required_regulation,
            })

    return pd.DataFrame(records)


def main():
    print("=" * 60)
    print("Case 2: AGC30 - 調整力必要量の予測モデル学習")
    print("=" * 60)

    # データ生成
    print("\n--- AGC30データ生成 (365日 × 48断面) ---")
    agc_df = generate_agc30_dataset(365)
    print(f"  データ: {len(agc_df)} レコード")
    print(f"  必要調整力: mean={agc_df['required_regulation'].mean():.1f} MW, "
          f"std={agc_df['required_regulation'].std():.1f} MW, "
          f"max={agc_df['required_regulation'].max():.1f} MW")

    # 特徴量
    feature_cols = [
        "hour", "month", "season",
        "demand", "demand_ramp", "net_demand",
        "solar_installed", "solar_output", "solar_forecast_error", "solar_ramp",
        "wind_installed", "wind_output", "wind_forecast_error", "wind_ramp",
        "renewable_ratio", "renewable_total",
        "thermal_online", "inertia_constant",
        "interconnection_flow", "temperature",
    ]
    X = agc_df[feature_cols].values
    y = agc_df["required_regulation"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- RandomForest ---
    print("\n--- RandomForest Regressor ---")
    rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    print(f"  MAE:  {mean_absolute_error(y_test, y_pred_rf):.2f} MW")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_rf)):.2f} MW")
    print(f"  R²:   {r2_score(y_test, y_pred_rf):.4f}")

    # --- GradientBoosting ---
    print("\n--- GradientBoosting Regressor ---")
    gb = GradientBoostingRegressor(n_estimators=200, max_depth=6, random_state=42)
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    print(f"  MAE:  {mean_absolute_error(y_test, y_pred_gb):.2f} MW")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_gb)):.2f} MW")
    print(f"  R²:   {r2_score(y_test, y_pred_gb):.4f}")

    # 保存
    artifacts = {
        "rf": rf, "gb": gb,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "feature_names": feature_cols,
        "agc_df": agc_df,
    }
    path = os.path.join(RESULTS_DIR, "agc_artifacts.pkl")
    with open(path, "wb") as f:
        pickle.dump(artifacts, f)
    print(f"\n保存: {path}")


if __name__ == "__main__":
    main()
