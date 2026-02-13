# Permutation Importance 解説書

## 1. 概要

Permutation Importance（順列特徴量重要度）は、特徴量の値を**ランダムにシャッフル**し、モデル性能の低下量で特徴量の重要度を測定する手法である。2001年にBreimanがRandomForestの論文で提案し、その後Fisherらにより一般化された。

**核心的なアイデア**: ある特徴量が重要なら、その値をランダムに並び替えたとき、モデルの予測精度が大きく低下するはずである。

```
元の精度: 95.6%
Feature A をシャッフル後: 90.1% → 重要度 = 5.5%
Feature B をシャッフル後: 95.4% → 重要度 = 0.2%
→ Feature A の方がはるかに重要
```

## 2. 数学的定式化

### 2.1 アルゴリズム

特徴量 $j$ のPermutation Importance:

$$PI_j = s - \frac{1}{K} \sum_{k=1}^{K} s_{j,k}$$

- $s$: 元のモデルスコア（accuracy, AUC等）
- $s_{j,k}$: 特徴量 $j$ の値を $k$ 回目のシャッフル後のスコア
- $K$: 繰り返し回数（分散推定のため）

### 2.2 手順

```
入力: 学習済みモデル f, テストデータ (X, y), 繰り返し回数 K

1. 元のスコア s = score(f, X, y) を計算
2. 各特徴量 j = 1, ..., p について:
   a. K 回繰り返し:
      - X の j 列目をランダムにシャッフル → X_shuffled
      - s_j,k = score(f, X_shuffled, y)
   b. PI_j = s - mean(s_j,1, ..., s_j,K)
   c. 標準偏差も計算: std_j = std(s_j,1, ..., s_j,K)
3. PI_j が大きい順に特徴量をランキング
```

### 2.3 train vs test での計算

| 計算対象 | 意味 | 推奨 |
|---------|------|------|
| **Train data** | モデルがどの特徴量に依存しているか | 過学習した特徴量も重要に見える |
| **Test data** | 汎化性能にどの特徴量が寄与するか | **推奨**（本実験で使用） |

## 3. 実装の詳細

### 3.1 使用ライブラリ

```python
from sklearn.inspection import permutation_importance

result = permutation_importance(
    model, X_test, y_test,
    n_repeats=30,        # シャッフル回数
    random_state=42,
    scoring='accuracy',  # 評価指標
)

# 結果
result.importances_mean   # 各特徴量の平均重要度
result.importances_std    # 標準偏差
result.importances        # 全繰り返しの結果 (n_features, n_repeats)
```

### 3.2 本実験での設定

- **モデル**: RandomForest, GradientBoosting
- **繰り返し回数**: 30
- **評価指標**: accuracy
- **データ**: テストデータ (114サンプル)

## 4. 結果の読み方

### 4.1 バープロット (`permutation_importance.png`)

```
横棒グラフ:
- Y軸: 特徴量名
- X軸: Mean Accuracy Decrease（精度の平均低下量）
- エラーバー: 30回の繰り返しにおける標準偏差

大きいほど → その特徴量が重要
0に近い → その特徴量はなくても性能が変わらない
負の値 → シャッフルで性能が上がった（ノイズ特徴量の可能性）
```

### 4.2 ボックスプロット (`permutation_importance_boxplot.png`)

```
30回のシャッフル結果の分布を表示:
- 中央線: 中央値
- 箱: 第1四分位～第3四分位（IQR）
- ヒゲ: 1.5×IQR
- 分布が広い → 結果が不安定（信頼性が低い）
```

## 5. 本実験の結果

### RandomForest

| 順位 | 特徴量 | Accuracy低下 | 解釈 |
|------|--------|-------------|------|
| 1 | worst area | 0.0108 ± 0.0123 | 最重要だが分散が大きい |
| 2 | compactness error | 0.0073 ± 0.0033 | 安定して重要 |
| 3 | mean concave points | 0.0073 ± 0.0068 | 中程度の安定性 |

### GradientBoosting

| 順位 | 特徴量 | Accuracy低下 | 解釈 |
|------|--------|-------------|------|
| 1 | worst concave points | 0.0614 ± 0.0192 | 圧倒的に重要 |
| 2 | worst texture | 0.0129 ± 0.0108 | — |
| 3 | worst smoothness | 0.0111 ± 0.0085 | — |

### 注目すべき乖離

| 特徴量 | SHAP順位 | Permutation順位 | 原因 |
|--------|---------|----------------|------|
| worst radius | 3 | **15** | worst areaと強い相関（r≈0.99） |
| worst perimeter | 4 | **27** | 同上（radius, areaと相関） |

## 6. 多重共線性の影響

Permutation Importanceの最大の弱点は**特徴量間の相関**である。

```
例: worst_area ≈ π × worst_radius²

worst_radius をシャッフルしても、
worst_area が残っていれば予測はほとんど変わらない。

→ worst_radius の重要度が過小評価される

SHAPでは worst_radius が3位だが、
Permutation Importance では15位に落ちる。
```

**対策**:
1. 相関する特徴量をグループ化してまとめてシャッフル
2. 相関行列を事前に確認し、結果を割り引いて解釈する
3. 他のXAI手法と組み合わせて検証する

## 7. 利点と限界

### 利点

- **モデル非依存**: 任意のモデルに適用可能
- **直感的**: 「シャッフルして性能が落ちたら重要」
- **実装が簡単**: scikit-learnに標準搭載
- **グローバルな重要度**: 全テストデータに対する評価
- **統計的信頼区間**: 繰り返しにより分散が推定可能

### 限界

- **多重共線性に弱い**: 相関する特徴量の重要度を過小評価
- **計算コスト**: 特徴量数 × 繰り返し回数 の前向き計算が必要
- **ローカル説明不可**: 個別予測の説明は提供しない
- **方向性の情報なし**: 「重要」はわかるが「どの方向に影響するか」は不明
- **テストデータのサイズ依存**: サンプルが少ないと不安定

## 8. 他手法との使い分け

| 目的 | Permutation Importance | SHAP | LIME |
|------|----------------------|------|------|
| グローバル重要度 | O | O | △（集約が必要） |
| ローカル説明 | X | O | O |
| 方向性の情報 | X | O | O |
| 多重共線性への耐性 | **弱い** | 中程度 | 中程度 |
| 計算コスト | 中 | 低（TreeSHAP）/ 高 | 中 |

## 9. 参考文献

- Breiman, L. (2001). "Random Forests." Machine Learning, 45(1), 5-32.
- Fisher, A., Rudin, C., & Dominici, F. (2019). "All Models are Wrong, but Many are Useful." JMLR.
- Molnar, C. (2022). "Interpretable Machine Learning." Chapter 8: Permutation Feature Importance.
