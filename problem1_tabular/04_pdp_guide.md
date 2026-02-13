# PDP / ICE (Partial Dependence Plot / Individual Conditional Expectation) 解説書

## 1. 概要

### PDP (Partial Dependence Plot)

PDP は Friedman (2001) が提案した手法で、特定の特徴量の値を変化させたときに**予測値がどう変化するか**をグローバルに可視化する。他の特徴量は周辺化（平均化）される。

### ICE (Individual Conditional Expectation)

ICE は Goldstein et al. (2015) が提案した PDP の拡張で、**個別サンプルごと**の応答曲線を描く。PDPが「平均的な効果」を示すのに対し、ICEは「個別の効果」を示す。

```
PDP = 全ICE曲線の平均

PDP だけでは:
  - 全サンプルで同じ傾向？
  - 一部のサンプルで逆方向の効果？
  → わからない

ICE を加えることで:
  - サンプル間の異質性 (heterogeneity) が明らかになる
```

## 2. 数学的定式化

### 2.1 Partial Dependence

特徴量 $x_S$ に対するPartial Dependence:

$$\hat{f}_S(x_S) = E_{x_C}\left[\hat{f}(x_S, x_C)\right] = \frac{1}{n}\sum_{i=1}^{n}\hat{f}(x_S, x_C^{(i)})$$

- $x_S$: 注目する特徴量（1つまたは2つ）
- $x_C$: その他の特徴量（complement）
- $x_C^{(i)}$: $i$ 番目の訓練サンプルにおける $x_C$ の値

### 2.2 ICE

サンプル $i$ のICE曲線:

$$\hat{f}_S^{(i)}(x_S) = \hat{f}(x_S, x_C^{(i)})$$

PDPとの関係:

$$\hat{f}_S(x_S) = \frac{1}{n}\sum_{i=1}^{n}\hat{f}_S^{(i)}(x_S)$$

### 2.3 2D Partial Dependence

2つの特徴量 $x_j, x_k$ の交互作用:

$$\hat{f}_{jk}(x_j, x_k) = \frac{1}{n}\sum_{i=1}^{n}\hat{f}(x_j, x_k, x_{C}^{(i)})$$

等高線やヒートマップで可視化。

## 3. 実装の詳細

### 3.1 使用ライブラリ

```python
from sklearn.inspection import PartialDependenceDisplay

# 1D PDP + ICE
PartialDependenceDisplay.from_estimator(
    model,
    X_test,
    features=[0, 1, 2],          # 特徴量インデックス
    kind="both",                   # "average" (PDP), "individual" (ICE), "both"
    subsample=50,                  # ICEに使うサンプル数
    ice_lines_kw={"alpha": 0.1},   # ICE線のスタイル
    pd_line_kw={"color": "red"},   # PDP線のスタイル
)

# 2D PDP
PartialDependenceDisplay.from_estimator(
    model,
    X_test,
    features=[(0, 1)],    # タプルで2D指定
    kind="average",
)
```

### 3.2 本実験での設定

- **モデル**: GradientBoosting（PDPと相性が良い）
- **対象特徴量**: 組み込み特徴量重要度の上位6特徴量
- **ICEサンプル数**: 50
- **2D PDP**: worst radius × worst perimeter

## 4. 結果の読み方

### 4.1 1D PDP + ICE (`pdp_ice_top6.png`)

```
各サブプロット:
- X軸: 特徴量の値
- Y軸: 予測値の変化（partial dependence）
- 赤い太線: PDP（全サンプルの平均効果）
- 青い細線: ICE（個別サンプルの効果）

読み方の例 (worst radius):
- 値が ~14 まではPDPがほぼ平坦
- ~14 を超えるとPDPが急降下（malignant方向）
- ICE線も概ね同方向 → 効果に異質性は少ない

worst concave points:
- 値が ~0.1 を超えると急降下
- ICE線にばらつきあり → 他の特徴量との交互作用の存在を示唆
```

### 4.2 2D PDP (`pdp_2d_interaction.png`)

```
等高線/ヒートマップ:
- X軸: worst radius
- Y軸: worst perimeter
- 色: 予測値

2つの特徴量が独立なら → 等高線が直交する
交互作用があれば → 等高線が曲がる

実際の結果:
- 両方が大きい領域で malignant の予測値が高い
- 自然な相関（周長 ≈ 2π × 半径）を反映
```

## 5. 本実験の結果

### GradientBoosting の組み込み特徴量重要度

| 順位 | 特徴量 | Importance | PDP から読み取れる傾向 |
|------|--------|-----------|---------------------|
| 1 | worst radius | 0.4355 | ~14 以上で malignant 方向に急変 |
| 2 | worst perimeter | 0.2715 | ~100 以上で malignant 方向 |
| 3 | worst concave points | 0.1065 | ~0.1 以上で malignant 方向 |
| 4 | worst texture | 0.0526 | 線形的に malignant に寄与 |
| 5 | mean concave points | 0.0312 | ~0.05 以上で malignant |
| 6 | texture error | 0.0269 | 弱い非線形効果 |

### 発見された重要な閾値

PDPにより、以下の臨床的に意味のある閾値が特定された:

- **worst radius > 14**: malignant リスクが急上昇
- **worst concave points > 0.1**: 形状不規則性の危険閾値
- **worst perimeter > 100**: 周長が大きいと malignant

## 6. PDPの仮定と限界

### 6.1 独立性の仮定

PDPは特徴量間の**独立性を仮定**している。

```
問題: worst_radius と worst_area は強く相関（r ≈ 0.99）

PDPの計算:
  worst_radius = 25 に固定し、
  他の全サンプルの worst_area を使って平均

→ worst_radius = 25 なのに worst_area = 200 という
  「あり得ない」組み合わせが含まれてしまう

結果: PDPの値が実際のデータ分布から外れた
      領域での予測を反映してしまう
```

**対策**: ALE (Accumulated Local Effects) plot を使用する。

### 6.2 その他の限界

- **交互作用の隠蔽**: PDPは平均化するため、交互作用が見えにくい → ICEで補完
- **高次元で困難**: 3つ以上の特徴量の同時PDPは可視化が難しい
- **計算コスト**: 特徴量のグリッド点数 × サンプル数 の前向き計算

## 7. PDP vs ICE vs ALE

| 手法 | 表示内容 | 独立性仮定 | 交互作用 | 計算コスト |
|------|---------|-----------|---------|-----------|
| **PDP** | 平均効果 | 必要 | 見えにくい | 中 |
| **ICE** | 個別効果 | 必要 | 見える | 中 |
| **ALE** | 累積局所効果 | **不要** | 部分的に可能 | 低 |

## 8. 利点と限界の総括

### 利点

- **直感的**: 「この特徴量が増えると予測はどう変わるか」が一目瞭然
- **非線形な関係を可視化**: 閾値効果やU字型の効果も捉えられる
- **ICEとの組み合わせ**: サンプル間の異質性を発見可能
- **2D PDP**: 交互作用の可視化（限定的ながら）

### 限界

- **独立性の仮定**: 相関する特徴量で不正確な結果
- **グローバルのみ**: 個別予測の説明は提供しない（ICEは除く）
- **方向性のみ**: 寄与の「大きさ」の定量的比較は難しい
- **因果関係ではない**: 相関の可視化に過ぎない

## 9. 参考文献

- Friedman, J.H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." Annals of Statistics.
- Goldstein, A. et al. (2015). "Peeking Inside the Black Box: Visualizing Statistical Learning with Plots of Individual Conditional Expectation." JCGS.
- Apley, D.W. & Zhu, J. (2020). "Visualizing the Effects of Predictor Variables in Black Box Supervised Learning Models." JRSS-B.
