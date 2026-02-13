# SHAP (SHapley Additive exPlanations) 解説書

## 1. 概要

SHAP は協力ゲーム理論の **Shapley値** を機械学習の特徴量帰属に応用した手法である。2017年に Lundberg & Lee によって提案され、現在最も広く使われるXAI手法の一つとなっている。

**核心的なアイデア**: 各特徴量を「プレイヤー」、モデル予測を「ゲームの報酬」とみなし、全プレイヤーの組み合わせにおける限界貢献度の加重平均として、各特徴量の寄与を公平に分配する。

## 2. 数学的定式化

### 2.1 Shapley値の定義

特徴量 $i$ のShapley値:

$$\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(|N|-|S|-1)!}{|N|!} \left[ f(S \cup \{i\}) - f(S) \right]$$

- $N$: 全特徴量の集合
- $S$: 特徴量 $i$ を含まない部分集合
- $f(S)$: 特徴量集合 $S$ のみを使った場合の予測値（他の特徴量は周辺化）

### 2.2 SHAP値の性質（公理）

| 公理 | 意味 |
|------|------|
| **Efficiency（効率性）** | $\sum_{i=1}^{N} \phi_i = f(x) - E[f(x)]$（全SHAP値の合計 = 予測値 - 基準値） |
| **Symmetry（対称性）** | 同じ貢献をする特徴量は同じSHAP値を持つ |
| **Dummy（ダミー）** | 予測に寄与しない特徴量のSHAP値は0 |
| **Additivity（加法性）** | 複合モデルのSHAP値 = 各モデルのSHAP値の和 |

### 2.3 TreeSHAP

木構造モデル（RandomForest, GradientBoosting等）に特化した高速アルゴリズム。通常のSHAP計算は $O(2^N)$ だが、TreeSHAPは $O(TLD^2)$（$T$=木の数、$L$=葉の数、$D$=深さ）で計算可能。

```
原理: 木の分岐構造を利用して、全ての特徴量部分集合の
      条件付き期待値を効率的に計算する。
```

## 3. 実装の詳細

### 3.1 使用ライブラリ

```python
import shap

# TreeSHAPの場合
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# モデル非依存（KernelSHAP）の場合
explainer = shap.KernelExplainer(model.predict_proba, X_train[:100])
shap_values = explainer.shap_values(X_test)
```

### 3.2 本実験での設定

- **モデル**: RandomForest (100 estimators)
- **Explainer**: TreeExplainer（TreeSHAP）
- **対象**: テストデータ全114サンプル
- **ターゲットクラス**: class 1 (benign)

## 4. 結果の読み方

### 4.1 Beeswarm Plot (`shap_summary_beeswarm.png`)

```
Y軸: 特徴量（重要度順）
X軸: SHAP値（右 = benignへの寄与、左 = malignantへの寄与）
色:  特徴量の実際の値（赤 = 高い、青 = 低い）
点:  各テストサンプル

読み方の例:
- worst area の赤い点が左に広がっている
  → worst area が大きい（赤）サンプルは malignant 方向に予測される
- worst concave points も同様のパターン
  → 凹凸が多いほど malignant
```

### 4.2 Waterfall Plot (`shap_waterfall_sample0.png`)

```
個別予測の「分解」を可視化:
- 基準値（全サンプル平均）からスタート
- 各特徴量の寄与を順に足し引きして最終予測値に到達
- 赤: 予測値を上げる（benign方向）
- 青: 予測値を下げる（malignant方向）
```

### 4.3 Dependence Plot (`shap_dependence_top.png`)

```
X軸: 特徴量の値
Y軸: その特徴量のSHAP値
色:  交互作用する別の特徴量

読み方:
- worst area が500以下 → SHAP値は正（benign方向）
- worst area が800以上 → SHAP値は負（malignant方向）
- 閾値周辺で急激な変化 → モデルの決定境界
```

## 5. 本実験の結果

### 特徴量重要度 Top 10 (mean |SHAP|)

| 順位 | 特徴量 | mean |SHAP| | 解釈 |
|------|--------|-------------|------|
| 1 | worst area | 0.0669 | 腫瘍の最大面積が最も決定的 |
| 2 | worst concave points | 0.0630 | 境界の凹点の数 |
| 3 | worst radius | 0.0487 | 腫瘍の最大半径 |
| 4 | worst perimeter | 0.0454 | 腫瘍の最大周長 |
| 5 | mean concave points | 0.0414 | 平均的な凹点の数 |
| 6 | mean concavity | 0.0294 | 平均的な凹み度合い |
| 7 | mean perimeter | 0.0279 | 平均周長 |
| 8 | mean radius | 0.0266 | 平均半径 |
| 9 | worst concavity | 0.0247 | 最大凹み度合い |
| 10 | mean area | 0.0231 | 平均面積 |

**医学的解釈**: 腫瘍のサイズ（area, radius, perimeter）と形状の不規則性（concave points, concavity）が乳がん診断の2大決定要因であることが、SHAPにより定量的に示された。

## 6. 利点と限界

### 利点

- 唯一の理論的に一貫性のある帰属手法（Efficiency公理を満たす）
- グローバル説明とローカル説明の両方を統一的に提供
- TreeSHAPにより木構造モデルに対して高速計算可能
- 特徴量間の交互作用も検出可能

### 限界

- KernelSHAP（モデル非依存版）は計算コストが高い
- 特徴量間の相関が強い場合、帰属の解釈に注意が必要
- ベースライン（期待値）の選択が結果に影響する
- 因果関係ではなく相関に基づく寄与度である

## 7. 参考文献

- Lundberg, S.M. & Lee, S.I. (2017). "A Unified Approach to Interpreting Model Predictions." NeurIPS 2017.
- Lundberg, S.M. et al. (2020). "From local explanations to global understanding with explainable AI for trees." Nature Machine Intelligence.
- Shapley, L.S. (1953). "A Value for n-Person Games." Contributions to the Theory of Games.
