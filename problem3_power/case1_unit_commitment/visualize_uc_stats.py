"""
UC問題の可視化: 需要曲線・発電機起動統計・再エネプロファイル
================================================================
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
    with open(os.path.join(RESULTS_DIR, "uc_artifacts.pkl"), "rb") as f:
        art = pickle.load(f)

    uc_df = art["uc_df"]
    generators = art["generators"]

    print("=" * 60)
    print("UC 可視化: 需要曲線・発電機統計・再エネ波形")
    print("=" * 60)

    # ========== 1. 需要曲線 (典型日) ==========
    print("\n--- 需要曲線 ---")

    # 季節ごとの典型日を抽出
    # uc_dfにはday列がないが、month列がある
    # 各時刻のユニークな需要データを取得（発電機0のデータで代表）
    sys_df = uc_df.groupby(uc_df.index // len(generators)).first().reset_index(drop=True)
    # monthでグループ化
    season_map = {1: "冬 (1月)", 2: "冬 (2月)", 3: "春 (3月)", 4: "春 (4月)",
                  5: "春 (5月)", 6: "夏 (6月)", 7: "夏 (7月)", 8: "夏 (8月)",
                  9: "秋 (9月)", 10: "秋 (10月)", 11: "秋 (11月)", 12: "冬 (12月)"}
    season_group = {1: "冬", 2: "冬", 3: "春", 4: "春", 5: "春", 6: "夏",
                    7: "夏", 8: "夏", 9: "秋", 10: "秋", 11: "秋", 12: "冬"}

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    colors_demand = {"gross": "#ef4444", "net": "#3b82f6", "solar": "#f59e0b", "wind": "#10b981"}

    for idx, (season, months) in enumerate([("冬", [1, 2, 12]), ("春", [3, 4, 5]),
                                              ("夏", [6, 7, 8]), ("秋", [9, 10, 11])]):
        ax = axes[idx // 2, idx % 2]
        mask = sys_df["month"].isin(months)
        season_data = sys_df[mask]

        # 時刻ごとの平均と範囲
        hourly = season_data.groupby("hour").agg({
            "demand_gross": ["mean", "std", "min", "max"],
            "net_demand": ["mean", "std"],
            "solar_output": ["mean", "std"],
            "wind_output": ["mean", "std"],
        })

        hours = hourly.index.values
        # グロス需要
        ax.fill_between(hours,
                        hourly[("demand_gross", "mean")] - hourly[("demand_gross", "std")],
                        hourly[("demand_gross", "mean")] + hourly[("demand_gross", "std")],
                        alpha=0.15, color=colors_demand["gross"])
        ax.plot(hours, hourly[("demand_gross", "mean")], color=colors_demand["gross"],
                linewidth=2.5, label="総需要")

        # ネット需要
        ax.fill_between(hours,
                        hourly[("net_demand", "mean")] - hourly[("net_demand", "std")],
                        hourly[("net_demand", "mean")] + hourly[("net_demand", "std")],
                        alpha=0.15, color=colors_demand["net"])
        ax.plot(hours, hourly[("net_demand", "mean")], color=colors_demand["net"],
                linewidth=2.5, linestyle="--", label="ネット需要")

        # 太陽光
        ax.fill_between(hours, 0, hourly[("solar_output", "mean")],
                        alpha=0.3, color=colors_demand["solar"])
        ax.plot(hours, hourly[("solar_output", "mean")], color=colors_demand["solar"],
                linewidth=1.5, label="太陽光出力")

        # 風力
        ax.fill_between(hours, 0, hourly[("wind_output", "mean")],
                        alpha=0.2, color=colors_demand["wind"])
        ax.plot(hours, hourly[("wind_output", "mean")], color=colors_demand["wind"],
                linewidth=1.5, label="風力出力")

        ax.set_title(f"{season}", fontsize=14, fontweight="bold")
        ax.set_xlabel("時刻 [h]")
        ax.set_ylabel("電力 [MW]")
        ax.set_xlim(0, 23)
        ax.set_xticks(range(0, 24, 3))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="upper left")

    plt.suptitle("季節別 需要曲線・再エネ出力プロファイル", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "uc_demand_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved: uc_demand_curves.png")

    # ========== 2. 年間需要・再エネ推移 ==========
    print("\n--- 年間推移 ---")
    fig, axes = plt.subplots(3, 1, figsize=(18, 14), sharex=True)

    # 日ごとの平均を計算（24時間単位）
    n_hours_per_day = 24
    n_days = len(sys_df) // n_hours_per_day
    daily_data = []
    for d in range(n_days):
        chunk = sys_df.iloc[d * n_hours_per_day:(d + 1) * n_hours_per_day]
        daily_data.append({
            "day": d,
            "demand_gross_mean": chunk["demand_gross"].mean(),
            "demand_gross_max": chunk["demand_gross"].max(),
            "net_demand_mean": chunk["net_demand"].mean(),
            "solar_mean": chunk["solar_output"].mean(),
            "solar_max": chunk["solar_output"].max(),
            "wind_mean": chunk["wind_output"].mean(),
        })
    daily_df = pd.DataFrame(daily_data)
    days = daily_df["day"].values

    # 需要
    ax = axes[0]
    ax.fill_between(days, daily_df["net_demand_mean"], daily_df["demand_gross_mean"],
                    alpha=0.3, color="#f59e0b", label="再エネ削減分")
    ax.plot(days, daily_df["demand_gross_mean"], color="#ef4444", linewidth=1, label="総需要 (日平均)")
    ax.plot(days, daily_df["demand_gross_max"], color="#ef4444", linewidth=0.5, alpha=0.5, linestyle=":", label="総需要 (日最大)")
    ax.plot(days, daily_df["net_demand_mean"], color="#3b82f6", linewidth=1, label="ネット需要 (日平均)")
    ax.set_ylabel("電力 [MW]")
    ax.set_title("年間需要推移", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 太陽光
    ax = axes[1]
    ax.fill_between(days, 0, daily_df["solar_max"], alpha=0.3, color="#f59e0b")
    ax.plot(days, daily_df["solar_max"], color="#f59e0b", linewidth=1, label="太陽光 (日最大)")
    ax.plot(days, daily_df["solar_mean"], color="#ea580c", linewidth=1, label="太陽光 (日平均)")
    ax.set_ylabel("太陽光出力 [MW]")
    ax.set_title("太陽光発電 年間推移", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 風力
    ax = axes[2]
    ax.fill_between(days, 0, daily_df["wind_mean"], alpha=0.3, color="#10b981")
    ax.plot(days, daily_df["wind_mean"], color="#10b981", linewidth=1, label="風力 (日平均)")
    ax.set_ylabel("風力出力 [MW]")
    ax.set_xlabel("日 (0 = 1/1)")
    ax.set_title("風力発電 年間推移", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 月区切り線
    for ax in axes:
        for m_start in [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]:
            ax.axvline(m_start, color="gray", alpha=0.2, linewidth=0.5)

    plt.suptitle("年間電力需給推移 (365日)", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "uc_annual_profile.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved: uc_annual_profile.png")

    # ========== 3. 発電機起動停止統計 ==========
    print("\n--- 発電機起動停止統計 ---")

    gen_names = generators["name"].values
    gen_types = generators["type"].values
    n_gen = len(gen_names)
    type_colors = {"coal": "#6b7280", "lng": "#3b82f6", "gt": "#ef4444", "pump": "#10b981"}

    # 各発電機の統計を計算
    stats = []
    for g in range(n_gen):
        g_data = uc_df.iloc[g::n_gen].reset_index(drop=True)
        commitments = g_data["commitment"].values

        # 起動回数 = 0→1の遷移回数
        startups = np.sum((commitments[1:] == 1) & (commitments[:-1] == 0))
        # 停止回数 = 1→0の遷移回数
        shutdowns = np.sum((commitments[1:] == 0) & (commitments[:-1] == 1))
        # 稼働率
        cf = commitments.mean()
        # 平均連続運転時間
        runs = []
        count = 0
        for c in commitments:
            if c == 1:
                count += 1
            else:
                if count > 0:
                    runs.append(count)
                count = 0
        if count > 0:
            runs.append(count)
        avg_run = np.mean(runs) if runs else 0

        stats.append({
            "name": gen_names[g],
            "type": gen_types[g],
            "capacity": generators.iloc[g]["capacity_mw"],
            "fuel_cost": generators.iloc[g]["fuel_cost"],
            "cf": cf,
            "startups": startups,
            "shutdowns": shutdowns,
            "avg_run_hours": avg_run,
        })

    stats_df = pd.DataFrame(stats)

    fig = plt.figure(figsize=(20, 16))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # (a) 稼働率
    ax = fig.add_subplot(gs[0, 0])
    colors = [type_colors[t] for t in stats_df["type"]]
    bars = ax.barh(stats_df["name"], stats_df["cf"], color=colors, alpha=0.85, edgecolor="white")
    ax.set_xlabel("稼働率 (0~1)")
    ax.set_title("(a) 発電機別 稼働率", fontweight="bold")
    ax.set_xlim(0, 1.05)
    for bar, val in zip(bars, stats_df["cf"]):
        ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", fontsize=9)
    ax.grid(True, axis="x", alpha=0.3)

    # (b) 起動回数
    ax = fig.add_subplot(gs[0, 1])
    bars = ax.barh(stats_df["name"], stats_df["startups"], color=colors, alpha=0.85, edgecolor="white")
    ax.set_xlabel("年間起動回数")
    ax.set_title("(b) 発電機別 起動回数", fontweight="bold")
    for bar, val in zip(bars, stats_df["startups"]):
        ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                f"{val}", va="center", fontsize=9)
    ax.grid(True, axis="x", alpha=0.3)

    # (c) 平均連続運転時間
    ax = fig.add_subplot(gs[0, 2])
    bars = ax.barh(stats_df["name"], stats_df["avg_run_hours"], color=colors, alpha=0.85, edgecolor="white")
    ax.set_xlabel("平均連続運転時間 [h]")
    ax.set_title("(c) 平均連続運転時間", fontweight="bold")
    for bar, val in zip(bars, stats_df["avg_run_hours"]):
        ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.0f}h", va="center", fontsize=9)
    ax.grid(True, axis="x", alpha=0.3)

    # (d) 稼働率 vs 燃料費
    ax = fig.add_subplot(gs[1, 0])
    for _, row in stats_df.iterrows():
        c = type_colors[row["type"]]
        ax.scatter(row["fuel_cost"], row["cf"], s=row["capacity"] * 0.5,
                   color=c, alpha=0.8, edgecolors="white", linewidth=1.5)
        ax.annotate(row["name"], (row["fuel_cost"], row["cf"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax.set_xlabel("燃料費 [JPY/kWh]")
    ax.set_ylabel("稼働率")
    ax.set_title("(d) 燃料費 vs 稼働率 (メリットオーダー)", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # (e) 時刻別起動パターン (ヒートマップ)
    ax = fig.add_subplot(gs[1, 1:])
    hourly_cf = np.zeros((n_gen, 24))
    for g in range(n_gen):
        g_data = uc_df.iloc[g::n_gen].reset_index(drop=True)
        for h in range(24):
            mask = g_data["hour"] == h
            hourly_cf[g, h] = g_data.loc[mask, "commitment"].mean()

    im = ax.imshow(hourly_cf, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_yticks(range(n_gen))
    ax.set_yticklabels(gen_names)
    ax.set_xticks(range(24))
    ax.set_xlabel("時刻 [h]")
    ax.set_title("(e) 時刻別 起動パターン (稼働率ヒートマップ)", fontweight="bold")
    plt.colorbar(im, ax=ax, label="稼働率", shrink=0.8)

    # 凡例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=type_colors[t], label=t.upper()) for t in ["coal", "lng", "gt", "pump"]]
    fig.legend(handles=legend_elements, loc="lower center", ncol=4, fontsize=11,
               bbox_to_anchor=(0.5, -0.02))

    plt.suptitle("発電機起動停止統計 (年間)", fontsize=18, fontweight="bold", y=1.02)
    plt.savefig(os.path.join(RESULTS_DIR, "uc_generator_stats.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved: uc_generator_stats.png")

    # ========== 4. 特定日のUCスケジュール ==========
    print("\n--- 典型日UCスケジュール ---")

    fig, axes = plt.subplots(2, 1, figsize=(18, 12), gridspec_kw={"height_ratios": [1, 2]})

    # 夏ピーク日 (7月中頃)
    target_day_start = 180 * n_hours_per_day * n_gen  # 約180日目
    target_day_end = target_day_start + n_hours_per_day * n_gen
    day_data = uc_df.iloc[target_day_start:target_day_end].copy()

    # 需要曲線
    ax = axes[0]
    sys_day = day_data.iloc[::n_gen].reset_index(drop=True)
    ax.fill_between(sys_day["hour"], 0, sys_day["solar_output"], alpha=0.4, color="#f59e0b", label="太陽光")
    ax.fill_between(sys_day["hour"], sys_day["solar_output"],
                    sys_day["solar_output"] + sys_day["wind_output"], alpha=0.4, color="#10b981", label="風力")
    ax.plot(sys_day["hour"], sys_day["demand_gross"], color="#ef4444", linewidth=2.5, label="総需要")
    ax.plot(sys_day["hour"], sys_day["net_demand"], color="#3b82f6", linewidth=2.5, linestyle="--", label="ネット需要")
    ax.set_ylabel("電力 [MW]")
    ax.set_title(f"夏季典型日 (Day {180}) - 需要と再エネ出力", fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 23)

    # UCスケジュール (ガントチャート風)
    ax = axes[1]
    for g in range(n_gen):
        g_day = day_data.iloc[g::n_gen].reset_index(drop=True)
        hours = g_day["hour"].values
        status = g_day["commitment"].values
        c = type_colors[gen_types[g]]

        for h_idx in range(len(hours)):
            if status[h_idx] == 1:
                ax.barh(g, 1, left=hours[h_idx], height=0.7, color=c, alpha=0.85, edgecolor="white", linewidth=0.5)

    ax.set_yticks(range(n_gen))
    ax.set_yticklabels([f"{gen_names[g]} ({generators.iloc[g]['capacity_mw']}MW)" for g in range(n_gen)])
    ax.set_xlabel("時刻 [h]")
    ax.set_title("発電機起動停止スケジュール", fontweight="bold")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 1))
    ax.grid(True, axis="x", alpha=0.3)
    ax.invert_yaxis()

    # 凡例
    legend_elements = [Patch(facecolor=type_colors[t], label={"coal": "石炭", "lng": "LNG", "gt": "GT", "pump": "揚水"}[t])
                       for t in ["coal", "lng", "gt", "pump"]]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)

    plt.suptitle("夏季典型日: 需要曲線と発電機起動停止計画", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "uc_daily_schedule.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  saved: uc_daily_schedule.png")

    # 統計サマリ出力
    print("\n--- 発電機統計サマリ ---")
    print(f"  {'名前':>8s}  {'種別':>5s}  {'容量':>5s}  {'燃料費':>6s}  {'稼働率':>6s}  {'起動数':>6s}  {'平均運転':>7s}")
    for _, r in stats_df.iterrows():
        print(f"  {r['name']:>8s}  {r['type']:>5s}  {r['capacity']:5.0f}  {r['fuel_cost']:6.1f}  "
              f"{r['cf']:6.3f}  {r['startups']:6.0f}  {r['avg_run_hours']:7.0f}h")


if __name__ == "__main__":
    main()
