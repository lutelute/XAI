"""
AGC30問題の可視化: PV・風力波形・調整力の時系列
=================================================
"""

import os, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def main():
    with open(os.path.join(RESULTS_DIR, "agc_artifacts.pkl"), "rb") as f:
        art = pickle.load(f)

    agc_df = art["agc_df"]
    feat = art["feature_names"]

    print("=" * 60)
    print("AGC30 可視化: PV・風力波形・調整力分析")
    print("=" * 60)

    slots_per_day = 48

    # ========== 1. 典型日のPV・風力波形 ==========
    print("\n--- 典型日 PV・風力波形 ---")

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    for idx, (label, day_start, day_end) in enumerate([
        ("冬季 (1月)", 0, 7),
        ("春季 (4月)", 90, 97),
        ("夏季 (7月)", 180, 187),
        ("秋季 (10月)", 270, 277),
    ]):
        ax = axes[idx // 2, idx % 2]
        week = agc_df[(agc_df["day"] >= day_start) & (agc_df["day"] < day_end)].copy()
        t = np.arange(len(week)) / slots_per_day  # 日単位

        ax.fill_between(t, 0, week["solar_output"], alpha=0.5, color="#f59e0b", label="太陽光出力")
        ax.fill_between(t, 0, week["wind_output"], alpha=0.4, color="#10b981", label="風力出力")
        ax.plot(t, week["demand"], color="#ef4444", linewidth=1, alpha=0.7, label="需要")
        ax.plot(t, week["net_demand"], color="#3b82f6", linewidth=1, alpha=0.7, label="ネット需要")

        ax.set_title(f"{label} (7日間)", fontsize=13, fontweight="bold")
        ax.set_xlabel("日")
        ax.set_ylabel("電力 [MW]")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 7)

    plt.suptitle("季節別 1週間の電力需給・再エネ出力波形", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "agc_seasonal_waveforms.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved: agc_seasonal_waveforms.png")

    # ========== 2. PV出力の詳細波形 (急変・予測誤差) ==========
    print("\n--- PV詳細波形 ---")

    fig, axes = plt.subplots(4, 1, figsize=(18, 18), sharex=True)

    # 夏季の代表的な10日間
    summer = agc_df[(agc_df["day"] >= 180) & (agc_df["day"] < 190)].copy()
    t = np.arange(len(summer)) / slots_per_day

    # (a) PV出力
    ax = axes[0]
    ax.fill_between(t, 0, summer["solar_output"], alpha=0.5, color="#f59e0b")
    ax.plot(t, summer["solar_output"], color="#ea580c", linewidth=0.8, label="太陽光出力")
    ax.set_ylabel("出力 [MW]")
    ax.set_title("(a) 太陽光発電出力", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (b) PV急変量 (ramp)
    ax = axes[1]
    ax.bar(t, summer["solar_ramp"], width=1/slots_per_day * 0.8, color="#ef4444", alpha=0.7)
    ax.axhline(0, color="gray", linewidth=0.5)
    # 急変発生箇所をハイライト
    high_ramp = summer["solar_ramp"] > summer["solar_ramp"].quantile(0.9)
    ax.scatter(t[high_ramp], summer["solar_ramp"].values[high_ramp],
               color="#dc2626", s=30, zorder=5, label=f"上位10%急変 (>{summer['solar_ramp'].quantile(0.9):.0f}MW)")
    ax.set_ylabel("急変量 |ΔP| [MW]")
    ax.set_title("(b) 太陽光急変量 (solar_ramp) - 雲通過等による瞬時変動", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (c) PV予測誤差
    ax = axes[2]
    ax.bar(t, summer["solar_forecast_error"], width=1/slots_per_day * 0.8, color="#f59e0b", alpha=0.7)
    high_err = summer["solar_forecast_error"] > summer["solar_forecast_error"].quantile(0.9)
    ax.scatter(t[high_err], summer["solar_forecast_error"].values[high_err],
               color="#dc2626", s=30, zorder=5, label=f"上位10%誤差 (>{summer['solar_forecast_error'].quantile(0.9):.0f}MW)")
    ax.set_ylabel("予測誤差 [MW]")
    ax.set_title("(c) 太陽光予測誤差 (solar_forecast_error)", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (d) 必要調整力
    ax = axes[3]
    ax.fill_between(t, 0, summer["required_regulation"], alpha=0.4, color="#8b5cf6")
    ax.plot(t, summer["required_regulation"], color="#7c3aed", linewidth=0.8, label="必要調整力")
    # 高調整力断面をハイライト
    high_reg = summer["required_regulation"] > summer["required_regulation"].quantile(0.9)
    ax.scatter(t[high_reg], summer["required_regulation"].values[high_reg],
               color="#dc2626", s=20, zorder=5, label="上位10%")
    ax.set_ylabel("必要調整力 [MW]")
    ax.set_xlabel("日 (Day 180起点)")
    ax.set_title("(d) 必要調整力 (required_regulation)", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle("夏季10日間: 太陽光波形と調整力の関係", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "agc_pv_detail.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved: agc_pv_detail.png")

    # ========== 3. 風力出力の詳細波形 ==========
    print("\n--- 風力詳細波形 ---")

    fig, axes = plt.subplots(3, 1, figsize=(18, 14), sharex=True)

    # (a) 風力出力
    ax = axes[0]
    ax.fill_between(t, 0, summer["wind_output"], alpha=0.4, color="#10b981")
    ax.plot(t, summer["wind_output"], color="#059669", linewidth=0.8, label="風力出力")
    ax.set_ylabel("出力 [MW]")
    ax.set_title("(a) 風力発電出力", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (b) 風力急変量
    ax = axes[1]
    ax.bar(t, summer["wind_ramp"], width=1/slots_per_day * 0.8, color="#10b981", alpha=0.7)
    ax.set_ylabel("急変量 |ΔP| [MW]")
    ax.set_title("(b) 風力急変量 (wind_ramp)", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # (c) 風力予測誤差
    ax = axes[2]
    ax.bar(t, summer["wind_forecast_error"], width=1/slots_per_day * 0.8, color="#06b6d4", alpha=0.7)
    ax.set_ylabel("予測誤差 [MW]")
    ax.set_xlabel("日 (Day 180起点)")
    ax.set_title("(c) 風力予測誤差 (wind_forecast_error)", fontweight="bold")
    ax.grid(True, alpha=0.3)

    plt.suptitle("夏季10日間: 風力発電の変動特性", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "agc_wind_detail.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved: agc_wind_detail.png")

    # ========== 4. 調整力の構成分析 ==========
    print("\n--- 調整力構成分析 ---")

    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # (a) 調整力のヒストグラム
    ax = fig.add_subplot(gs[0, 0])
    ax.hist(agc_df["required_regulation"], bins=80, color="#8b5cf6", alpha=0.7, edgecolor="white")
    ax.axvline(agc_df["required_regulation"].mean(), color="#ef4444", linewidth=2,
               linestyle="--", label=f'平均: {agc_df["required_regulation"].mean():.0f} MW')
    ax.axvline(agc_df["required_regulation"].quantile(0.95), color="#f59e0b", linewidth=2,
               linestyle="--", label=f'95%ile: {agc_df["required_regulation"].quantile(0.95):.0f} MW')
    ax.set_xlabel("必要調整力 [MW]")
    ax.set_ylabel("頻度")
    ax.set_title("(a) 必要調整力の分布", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (b) 時刻別調整力
    ax = fig.add_subplot(gs[0, 1])
    hourly_reg = agc_df.groupby(agc_df["hour"].astype(int))["required_regulation"].agg(["mean", "std", "max"])
    hours = hourly_reg.index
    ax.fill_between(hours, hourly_reg["mean"] - hourly_reg["std"],
                    hourly_reg["mean"] + hourly_reg["std"], alpha=0.3, color="#8b5cf6")
    ax.plot(hours, hourly_reg["mean"], color="#7c3aed", linewidth=2, label="平均")
    ax.plot(hours, hourly_reg["max"], color="#ef4444", linewidth=1, linestyle=":", alpha=0.7, label="最大")
    ax.set_xlabel("時刻 [h]")
    ax.set_ylabel("必要調整力 [MW]")
    ax.set_title("(b) 時刻別 必要調整力", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (c) 月別調整力
    ax = fig.add_subplot(gs[0, 2])
    monthly_reg = agc_df.groupby("month")["required_regulation"].agg(["mean", "std", "max"])
    ax.bar(monthly_reg.index, monthly_reg["mean"], color="#8b5cf6", alpha=0.7, edgecolor="white", label="平均")
    ax.errorbar(monthly_reg.index, monthly_reg["mean"], yerr=monthly_reg["std"],
                fmt="none", color="#333", capsize=3)
    ax.scatter(monthly_reg.index, monthly_reg["max"], color="#ef4444", s=50, zorder=5, label="最大")
    ax.set_xlabel("月")
    ax.set_ylabel("必要調整力 [MW]")
    ax.set_title("(c) 月別 必要調整力", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (d) solar_ramp vs 調整力
    ax = fig.add_subplot(gs[1, 0])
    sample = agc_df.sample(3000, random_state=42)
    sc = ax.scatter(sample["solar_ramp"], sample["required_regulation"],
                    c=sample["hour"], cmap="twilight", s=8, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="時刻 [h]")
    ax.set_xlabel("太陽光急変量 [MW]")
    ax.set_ylabel("必要調整力 [MW]")
    ax.set_title("(d) 太陽光急変量 vs 調整力", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # (e) solar_forecast_error vs 調整力
    ax = fig.add_subplot(gs[1, 1])
    sc = ax.scatter(sample["solar_forecast_error"], sample["required_regulation"],
                    c=sample["solar_ramp"], cmap="YlOrRd", s=8, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="太陽光急変量 [MW]")
    ax.set_xlabel("太陽光予測誤差 [MW]")
    ax.set_ylabel("必要調整力 [MW]")
    ax.set_title("(e) 太陽光予測誤差 vs 調整力", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # (f) 再エネ比率 vs 調整力
    ax = fig.add_subplot(gs[1, 2])
    sc = ax.scatter(sample["renewable_ratio"] * 100, sample["required_regulation"],
                    c=sample["demand_ramp"].abs(), cmap="coolwarm", s=8, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="|需要変化率| [MW/30min]")
    ax.set_xlabel("再エネ比率 [%]")
    ax.set_ylabel("必要調整力 [MW]")
    ax.set_title("(f) 再エネ比率 vs 調整力", fontweight="bold")
    ax.grid(True, alpha=0.3)

    plt.suptitle("AGC30 調整力の構成分析", fontsize=18, fontweight="bold", y=1.01)
    plt.savefig(os.path.join(RESULTS_DIR, "agc_regulation_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved: agc_regulation_analysis.png")

    # ========== 5. PV日射量プロファイル (日単位パターン) ==========
    print("\n--- PV日射量プロファイル ---")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # (a) 時刻別PV出力 (全データ)
    ax = axes[0]
    for day in np.random.choice(agc_df["day"].unique(), 30, replace=False):
        day_data = agc_df[agc_df["day"] == day]
        ax.plot(day_data["hour"], day_data["solar_output"], alpha=0.15, color="#f59e0b", linewidth=0.8)
    # 平均
    hourly_solar = agc_df.groupby(agc_df["hour"].astype(int))["solar_output"].mean()
    ax.plot(hourly_solar.index, hourly_solar.values, color="#dc2626", linewidth=2.5, label="平均")
    ax.set_xlabel("時刻 [h]")
    ax.set_ylabel("太陽光出力 [MW]")
    ax.set_title("(a) 太陽光出力の日変化パターン", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (b) 時刻別風力出力
    ax = axes[1]
    for day in np.random.choice(agc_df["day"].unique(), 30, replace=False):
        day_data = agc_df[agc_df["day"] == day]
        ax.plot(day_data["hour"], day_data["wind_output"], alpha=0.15, color="#10b981", linewidth=0.8)
    hourly_wind = agc_df.groupby(agc_df["hour"].astype(int))["wind_output"].mean()
    ax.plot(hourly_wind.index, hourly_wind.values, color="#059669", linewidth=2.5, label="平均")
    ax.set_xlabel("時刻 [h]")
    ax.set_ylabel("風力出力 [MW]")
    ax.set_title("(b) 風力出力の日変化パターン", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (c) PV設備容量別の出力分布
    ax = axes[2]
    low_cap = agc_df[agc_df["solar_installed"] < agc_df["solar_installed"].quantile(0.33)]
    mid_cap = agc_df[(agc_df["solar_installed"] >= agc_df["solar_installed"].quantile(0.33)) &
                     (agc_df["solar_installed"] < agc_df["solar_installed"].quantile(0.66))]
    high_cap = agc_df[agc_df["solar_installed"] >= agc_df["solar_installed"].quantile(0.66)]

    for data, label, color in [(low_cap, "低容量", "#fbbf24"),
                                (mid_cap, "中容量", "#f59e0b"),
                                (high_cap, "高容量", "#dc2626")]:
        hourly = data.groupby(data["hour"].astype(int))["solar_output"].mean()
        ax.plot(hourly.index, hourly.values, linewidth=2, color=color, label=label)
    ax.set_xlabel("時刻 [h]")
    ax.set_ylabel("太陽光出力 [MW]")
    ax.set_title("(c) PV設備容量別 出力パターン", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle("再エネ出力の日変化パターン", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "agc_renewable_profiles.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved: agc_renewable_profiles.png")

    # 統計出力
    print("\n--- AGC30 統計サマリ ---")
    print(f"  必要調整力: mean={agc_df['required_regulation'].mean():.0f} MW, "
          f"std={agc_df['required_regulation'].std():.0f} MW, "
          f"max={agc_df['required_regulation'].max():.0f} MW, "
          f"95%ile={agc_df['required_regulation'].quantile(0.95):.0f} MW")
    print(f"  太陽光出力: mean={agc_df['solar_output'].mean():.0f} MW, max={agc_df['solar_output'].max():.0f} MW")
    print(f"  風力出力: mean={agc_df['wind_output'].mean():.0f} MW, max={agc_df['wind_output'].max():.0f} MW")
    print(f"  太陽光急変: mean={agc_df['solar_ramp'].mean():.0f} MW, max={agc_df['solar_ramp'].max():.0f} MW")
    print(f"  太陽光予測誤差: mean={agc_df['solar_forecast_error'].mean():.0f} MW, max={agc_df['solar_forecast_error'].max():.0f} MW")
    print(f"  再エネ比率: mean={agc_df['renewable_ratio'].mean()*100:.1f}%, max={agc_df['renewable_ratio'].max()*100:.1f}%")


if __name__ == "__main__":
    main()
