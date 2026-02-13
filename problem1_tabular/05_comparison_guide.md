# 表形式XAI手法比較 解説書

## 1. 概要

本解説書では、乳がん診断データセット（Breast Cancer Wisconsin）に対して適用した4つのXAI手法（SHAP, LIME, Permutation Importance, Tree Feature Importance）の比較分析結果を詳細に解説する。

**核心的な問い**: 異なるXAI手法は同じ結論を導くのか？一致する場合と乖離する場合の原因は何か？

## 2. 比較の方法論

### 2.1 正規化

各手法の重要度を [0, 1] に正規化して比較可能にした:

$$\text{normalized}_j = \frac{\text{importance}_j}{\max_k(\text{importance}_k)}$$

### 2.2 ランキング相関（Spearman）

Spearmanの順位相関係数 $\rho$ で手法間の一致度を定量化:

$$\rho = 1 - \frac{6\sum d_i^2}{n(n^2 - 1)}$$

- $d_i$: $i$ 番目の特徴量のランキング差
- $\rho = 1$: 完全一致、$\rho = 0$: 無相関、$\rho = -1$: 完全逆相関

## 3. 結果の読み方

### 3.1 正規化重要度バープロット (`comparison_bar.png`)

```
X軸: 特徴量（SHAP順位で並べ替え）
Y軸: 正規化重要度（0〜1）
色:  手法ごと（5本の棒が並列）

読み方:
- 全手法で高い棒 → 信頼性の高い重要特徴量
- 手法によって大きく異なる → その特徴量の解釈に注意が必要
```

### 3.2 相関ヒートマップ (`comparison_correlation.png`)

```
5×5 の行列:
- 対角: 自己相関 = 1.000
- 緑: 高い一致（ρ > 0.7）
- 黄: 中程度の一致（0.4 < ρ < 0.7）
- 赤: 低い一致（ρ < 0.4）
```

## 4. 詳細分析

### 4.1 高い一致を示すペア

#### SHAP ↔ Tree Feature Importance (RF): ρ = 0.974

```
なぜ一致するか:
- TreeSHAP は木の分岐構造を利用して Shapley 値を計算
- Tree Feature Importance は木の分岐での不純度減少を合計
- 両方とも「木がその特徴量をどれだけ活用しているか」を反映
- 同じモデル（RandomForest）に対する異なる視点だが、本質的に同じ情報源

ただし:
- 完全に同一ではない（ρ = 0.974 ≠ 1.000）
- Tree Importance は分岐頻度を重視、SHAP は予測への寄与を重視
- 高頻度だが寄与が小さい分岐では差が出る
```

#### SHAP ↔ LIME: ρ = 0.904

```
なぜ一致するか:
- SHAPの定理: 「3つの公理を満たす唯一の加法的帰属手法」
- LIMEも加法的（線形モデル）による帰属
- 十分なサンプル数でLIMEはSHAPに近づくことが理論的に示されている
  (Lundberg & Lee, 2017: "LIME as a special case of SHAP")

不一致の原因:
- LIMEの摂動サンプリングによるランダム性
- LIMEの連続値離散化による情報損失
- 近傍カーネルの幅の影響
```

### 4.2 低い一致を示すペア

#### Permutation Importance ↔ Tree Feature Importance (GB): ρ = 0.026

```
ほぼ無相関である理由:

1. モデルの違い:
   - Permutation: RandomForest に適用
   - Tree(GB): GradientBoosting の組み込み重要度
   - 異なるモデルの「重要度」を比較している

2. 多重共線性の影響:
   - Breast Cancer データセットは特徴量間の相関が非常に高い
   - worst_radius, worst_perimeter, worst_area は r > 0.95
   - Permutation は相関特徴量の重要度を過小評価する
   - Tree Importance は相関に比較的ロバスト

3. GBの特性:
   - GBは少数の特徴量に集中的に依存する傾向
   - worst_radius (43.6%) + worst_perimeter (27.2%) = 70.8%
   - RFはより多くの特徴量を均等に使う
```

### 4.3 具体的な乖離事例

#### worst radius: SHAP 3位 → Permutation 15位

```
原因分析:

worst_radius と worst_area の相関: r ≈ 0.99
(area ≈ π × radius²)

SHAPの場合:
  - 各特徴量の限界貢献度を計算
  - worst_radius の「独自の寄与」も考慮
  → 3位

Permutation Importanceの場合:
  - worst_radius をシャッフルしても
  - worst_area がほぼ同じ情報を持っているので
  - 予測精度はほとんど低下しない
  → 15位（大幅に過小評価）

教訓:
  特徴量間に強い相関がある場合、
  Permutation Importance の結果を鵜呑みにしてはいけない。
```

## 5. 手法選択のガイドライン

### 5.1 目的別の推奨手法

| 目的 | 第一推奨 | 第二推奨 | 避けるべき |
|------|---------|---------|-----------|
| 特徴量の全体的重要度 | SHAP | Tree Importance | Permutation（相関時） |
| 個別予測の説明 | SHAP Waterfall | LIME | Permutation, PDP |
| 特徴量-予測の関数関係 | PDP/ICE | SHAP Dependence | — |
| 非技術者への説明 | LIME | PDP | SHAP（複雑すぎる） |
| 規制対応（根拠の提示） | SHAP | LIME | — |
| 高速な概要把握 | Tree Importance | Permutation | LIME（遅い） |

### 5.2 データ特性別の推奨

| データの特性 | 推奨手法 | 理由 |
|------------|---------|------|
| 特徴量間の相関が低い | Permutation + SHAP | Permutationも正確 |
| 特徴量間の相関が高い | **SHAP が最優先** | Permutationは不正確に |
| 非線形な効果がある | PDP/ICE + SHAP Dependence | 関数関係の可視化 |
| サンプル数が少ない | SHAP > LIME | LIMEは不安定に |

## 6. 複数手法を組み合わせるメリット

### 6.1 一致の確認（Triangulation）

```
SHAP Top 3: worst_area, worst_concave_points, worst_radius
LIME Top 3: worst_area, worst_concave_points, worst_radius
Tree  Top 3: worst_area, worst_concave_points, worst_radius

→ 3手法が一致 = 高い信頼性
→ この結果を安心して報告・活用できる
```

### 6.2 不一致の発見

```
SHAP:        worst_perimeter = 4位
Permutation: worst_perimeter = 27位

→ 不一致の原因を調査
→ worst_area との強い相関を発見
→ 「真の独立した重要度」と「冗長性を含む重要度」の違いを理解
→ より深い洞察が得られる
```

### 6.3 相補的な情報

```
SHAP:        「worst_area が最も重要」（What）
PDP/ICE:     「worst_area が 500 を超えると malignant リスクが急上昇」（How）
LIME:        「このサンプルでは worst_area > 1033 が malignant の主因」（Why this）

→ 3つを組み合わせて初めて完全な説明になる
```

## 7. 注意事項

### 7.1 XAIの結果は「相関」であり「因果」ではない

```
「worst_area が大きい → malignant」
は
「worst_area が大きいことが malignant の原因」
を意味しない。

XAI は「モデルが何を見ているか」を示すが、
「なぜその特徴量がそうなるのか」は示さない。
```

### 7.2 モデルが正しいとは限らない

```
XAI はモデルの判断根拠を説明するが、
モデル自体が間違った相関を学習している可能性がある。

例: モデルが "mean smoothness" を重視 →
    実際には交絡変数（confounding variable）かもしれない
```

## 8. 参考文献

- Lundberg, S.M. & Lee, S.I. (2017). "A Unified Approach to Interpreting Model Predictions." NeurIPS.
- Ribeiro, M.T. et al. (2016). "Why Should I Trust You?" KDD.
- Hooker, S. et al. (2019). "A Benchmark for Interpretability Methods in Deep Neural Networks." NeurIPS.
- Krishna, S. et al. (2022). "The Disagreement Problem in Explainable Machine Learning." ICML.
