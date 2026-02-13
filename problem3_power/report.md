# 電力系統における XAI 適用 報告書

## 1. 概要

本報告書では、電力系統の2つの重要問題に対してXAI（説明可能AI）手法を適用し、MLモデルの判断根拠を分析した結果を報告する。

| Case | 問題 | タスク | モデル性能 |
|------|------|--------|-----------|
| Case 1 | 発電機起動停止計画 (UC) | 2値分類 (起動/停止) | Accuracy 100% |
| Case 2 | AGC30 調整力必要量予測 | 回帰 (MW) | R²=0.97, MAE=32MW |

各Caseに対して **SHAP, LIME, Permutation Importance, PDP/ICE** の4手法を適用し、手法間の比較も行った。

---

## 2. Case 1: 発電機起動停止計画 (Unit Commitment)

### 2.1 問題設定

- **系統構成**: 10機の発電機（石炭3, LNG3, GT2, 揚水2）
- **データ**: 365日 × 24時間 × 10機 = 87,600サンプル
- **特徴量**: ネット需要, 時刻, 燃料費, 発電機特性, 前時刻の状態, 再エネ比率 等 (19特徴量)
- **ターゲット**: 起動(1) / 停止(0)

### 2.2 SHAP分析結果

**特徴量重要度 Top 5:**

| 順位 | 特徴量 | mean |SHAP| | 電力系統における意味 |
|------|--------|-------------|---------------------|
| 1 | **net_demand** | 0.0430 | 再エネ差引後の正味需要 → 必要供給力の直接的な決定要因 |
| 2 | **hour** | 0.0413 | 時刻 → 負荷カーブに連動、ピーク/オフピークの判断 |
| 3 | **prev_status** | 0.0353 | 前時刻の起動状態 → min up/down time制約の反映 |
| 4 | **is_pump** | 0.0326 | 揚水発電かどうか → 運用パターンが他と根本的に異なる |
| 5 | **fuel_cost** | 0.0311 | 燃料費 → メリットオーダーの基本要素 |

**電力系統としての解釈:**

SHAPにより、UCの判断は以下の3層構造であることが明らかになった:

```
第1層: 系統需給バランス (net_demand, hour)
  → 「いくら供給力が必要か」の判断

第2層: 発電機の運用制約 (prev_status, min_up_h, min_down_h)
  → 「この機を動かせるか/止められるか」の制約

第3層: 経済性 (fuel_cost, startup_cost)
  → 「どの機から起動するか」のメリットオーダー
```

### 2.3 LIME分析結果

個別予測の説明例:

- **起動判断**: `net_demand > 2100` かつ `fuel_cost <= 7.5` → 需要が高く安い機は起動
- **停止判断**: `net_demand <= 1500` かつ `is_gt = 1` → 需要が低くGTは停止

### 2.4 Permutation Importance

net_demand と hour のみが有意な重要度を示した。prev_status, fuel_cost 等はPermutation Importanceでは0に近い。

**原因**: モデルが100%の精度で学習しており、特徴量間の組み合わせで完全に判断を再現できるため、個別特徴量のシャッフルでは性能が落ちにくい。

### 2.5 PDP/ICE

- **net_demand**: ~1500MW以下で停止確率が急上昇、~2000MW以上でほぼ全機起動
- **hour**: 深夜(0-5時)に停止確率上昇、朝(6-8時)に起動の判断
- **fuel_cost**: 8円/kWh以上の高コスト機は停止されやすい

### 2.6 手法間比較

Spearman相関が全体的に低い (0.14~0.42)。これはUC問題の特性に起因する:
- 完全に学習できるルールベース問題では、手法間の乖離が大きくなる
- 特徴量間の強い相互作用（需要×機種×コスト）が各手法で異なる形で検出される

---

## 3. Case 2: AGC30 調整力必要量予測

### 3.1 問題設定

- **データ**: 365日 × 48断面 = 17,520サンプル
- **特徴量**: 需要, 太陽光/風力出力・予測誤差・急変, 慣性定数, 連系線 等 (20特徴量)
- **ターゲット**: 必要調整力 [MW]（mean=345MW, max=2488MW）

### 3.2 SHAP分析結果

**特徴量重要度 Top 5:**

| 順位 | 特徴量 | mean |SHAP| (MW) | 電力系統における意味 |
|------|--------|---------------|---------------------|
| 1 | **solar_ramp** | 78.3 | 太陽光の急変量 → 雲通過等による瞬時変動への対応 |
| 2 | **solar_forecast_error** | 71.3 | 太陽光予測誤差 → 予測と実績の乖離への対応 |
| 3 | **demand_ramp** | 50.0 | 需要の時間変化率 → 朝夕のランプ対応 |
| 4 | **wind_ramp** | 29.0 | 風力の急変量 → 風況変化への対応 |
| 5 | **wind_forecast_error** | 28.0 | 風力予測誤差 → 予測精度の影響 |

**電力系統としての重要な知見:**

```
調整力要件の構成比（SHAP値から推定）:

  太陽光変動対応: 58%  (solar_ramp + solar_forecast_error)
  ├─ 太陽光急変:    30%
  └─ 太陽光予測誤差: 28%

  需要変動対応:   19%  (demand_ramp)

  風力変動対応:   22%  (wind_ramp + wind_forecast_error)
  ├─ 風力急変:      11%
  └─ 風力予測誤差:  11%

→ 太陽光の変動が調整力要件の最大の駆動要因
→ 太陽光予測精度の向上が調整力コスト削減に最も効果的
```

### 3.3 SHAP Dependence Plots

- **solar_ramp**: 急変量に対してほぼ線形に調整力が増加。500MW超の急変で+300MW以上の調整力が必要
- **solar_forecast_error**: 予測誤差200MW以下ではほぼ一定、200MW超で急増
- **demand_ramp**: 正負両方向で調整力が増加（上げ/下げ両方の調整が必要）

### 3.4 2D PDP: 太陽光予測誤差 × 風力予測誤差

太陽光・風力の予測誤差が同時に大きい場合、調整力要件は**加算以上に増加**する（交互作用効果）。これは複合的な変動に対する非線形な調整力需要を示している。

### 3.5 LIME分析: 高調整力 vs 低調整力

**高調整力断面** (1300MW):
- `solar_ramp > 800` → +400MW
- `solar_forecast_error > 600` → +300MW
- `demand_ramp > 200` → +100MW

**低調整力断面** (60MW):
- `solar_ramp <= 50` → 太陽光急変なし
- `wind_forecast_error <= 30` → 風力予測精度良好
- 夜間帯（太陽光影響なし）

### 3.6 Permutation Importance

| 順位 | 特徴量 | MAE増加 (MW) |
|------|--------|-------------|
| 1 | solar_forecast_error | 74.1 |
| 2 | solar_ramp | 70.2 |
| 3 | demand_ramp | 47.8 |
| 4 | wind_forecast_error | 21.4 |
| 5 | wind_ramp | 20.1 |

SHAPと上位5特徴量は一致。PermutationではSHAP 1位の solar_ramp が2位に入れ替わっている（太陽光予測誤差と急変量の相関が影響）。

### 3.7 手法間比較

SHAP↔LIME: ρ=0.49（中程度）。上位特徴量は一致するが、中位以下で乖離。回帰問題ではLIMEの離散化が粗くなりやすい。

---

## 4. 2ケース横断の統合分析

### 4.1 XAI手法の適性比較

| 観点 | UC (分類) | AGC30 (回帰) |
|------|----------|-------------|
| SHAP | 判断の3層構造を明確に分離 | 調整力の構成比を定量化 |
| LIME | 起動/停止の条件を直感的に表示 | 高/低調整力の要因を個別説明 |
| Permutation | 完全学習モデルで低感度 | SHAP上位と概ね一致 |
| PDP | 需要・時刻の閾値を特定 | 太陽光急変との非線形関係を可視化 |

### 4.2 電力系統へのXAI適用の価値

| 価値 | 具体例 |
|------|--------|
| **運用判断の透明化** | UC: 「なぜこの機が起動されたか」を燃料費・需要・制約の観点で説明 |
| **予測精度改善の優先順位付け** | AGC: 太陽光予測精度が調整力コストに最も影響 → 太陽光予測の投資効果が最大 |
| **制度設計への示唆** | AGC: 太陽光58%、風力22%、需要19% → 変動電源のコスト負担の根拠 |
| **異常検知** | UC: SHAPが通常と異なるパターン → 制約違反や異常な市場状況の検出 |
| **系統計画** | PDP: 再エネ比率と調整力の関係 → 将来の再エネ導入量に対する調整力見通し |

---

## 5. 生成ファイル一覧

### Case 1: UC

| ファイル | 内容 |
|---------|------|
| `uc_shap_beeswarm.png` | SHAP Beeswarm - 全特徴量の寄与分布 |
| `uc_shap_bar.png` | SHAP 特徴量重要度バー |
| `uc_shap_dep_net_demand.png` | SHAP Dependence: ネット需要 |
| `uc_shap_dep_hour.png` | SHAP Dependence: 時刻 |
| `uc_shap_waterfall_commit.png` | 起動判断のWaterfall |
| `uc_shap_waterfall_stop.png` | 停止判断のWaterfall |
| `uc_lime_commit.png` | LIME: 起動判断の説明 |
| `uc_lime_stop.png` | LIME: 停止判断の説明 |
| `uc_lime_global.png` | LIME グローバル重要度 |
| `uc_permutation.png` | Permutation Importance |
| `uc_pdp_top4.png` | PDP+ICE 上位4特徴量 |
| `uc_method_correlation.png` | 手法間Spearman相関 |
| `uc_method_comparison.png` | 手法比較バープロット |

### Case 2: AGC30

| ファイル | 内容 |
|---------|------|
| `agc_shap_beeswarm.png` | SHAP Beeswarm - 調整力の駆動要因 |
| `agc_shap_bar.png` | SHAP 特徴量重要度バー |
| `agc_shap_dep_solar_ramp.png` | SHAP Dependence: 太陽光急変 |
| `agc_shap_dep_solar_forecast_error.png` | SHAP Dependence: 太陽光予測誤差 |
| `agc_shap_dep_demand_ramp.png` | SHAP Dependence: 需要変化率 |
| `agc_shap_dep_wind_ramp.png` | SHAP Dependence: 風力急変 |
| `agc_shap_waterfall_high.png` | 高調整力断面のWaterfall |
| `agc_shap_waterfall_low.png` | 低調整力断面のWaterfall |
| `agc_lime_high.png` | LIME: 高調整力の説明 |
| `agc_lime_low.png` | LIME: 低調整力の説明 |
| `agc_lime_global.png` | LIME グローバル重要度 |
| `agc_permutation.png` | Permutation Importance |
| `agc_pdp_top4.png` | PDP+ICE 上位4特徴量 |
| `agc_pdp_2d_solar_wind.png` | 2D PDP: 太陽光×風力予測誤差の交互作用 |
| `agc_method_correlation.png` | 手法間Spearman相関 |
| `agc_method_comparison.png` | 手法比較バープロット |

---

## 6. 再現手順

```bash
cd /Users/shigenoburyuto/Documents/GitHub/XAI

# Case 1: UC
python problem3_power/case1_unit_commitment/generate_and_train.py
python problem3_power/case1_unit_commitment/xai_analysis.py

# Case 2: AGC30
python problem3_power/case2_agc30/generate_and_train.py
python problem3_power/case2_agc30/xai_analysis.py
```
