# LIME (Local Interpretable Model-agnostic Explanations) 解説書

## 1. 概要

LIME は2016年にRibeiroらによって提案された、**モデル非依存**のXAI手法である。任意のブラックボックスモデルに対して、**個別予測の局所的な説明**を提供する。

**核心的なアイデア**: 入力サンプルの近傍で摂動データを生成し、その領域でのブラックボックスモデルの振る舞いを**解釈可能な線形モデル**で近似する。

```
グローバルには複雑 → ローカルには単純
(非線形モデル)       (線形近似)
```

## 2. 数学的定式化

### 2.1 最適化問題

LIMEの説明モデル $g$ は以下の最適化で求められる:

$$\xi(x) = \arg\min_{g \in G} \; \mathcal{L}(f, g, \pi_x) + \Omega(g)$$

- $f$: 元のブラックボックスモデル
- $g$: 解釈可能なモデル（線形回帰など）
- $\pi_x$: サンプル $x$ からの距離に基づくカーネル（近いほど重みが大きい）
- $\Omega(g)$: モデル $g$ の複雑さペナルティ（特徴量数の制約）

### 2.2 近傍カーネル

$$\pi_x(z) = \exp\left(-\frac{D(x, z)^2}{\sigma^2}\right)$$

$D(x, z)$ は入力空間での距離関数。近いサンプルほど重みが大きくなる。

### 2.3 アルゴリズム

```
1. 説明したいサンプル x を選択
2. x の近傍で N 個の摂動サンプル z_1, ..., z_N を生成
   - 連続値: ガウスノイズを加える
   - カテゴリ: ランダムに置換
3. 各摂動サンプルに対してブラックボックスモデルの予測を取得
   f(z_1), ..., f(z_N)
4. x からの距離に基づく重み π_x(z_i) を計算
5. 重み付き線形回帰を解いて説明モデル g を学習
6. g の係数が各特徴量の局所的寄与度
```

## 3. 実装の詳細

### 3.1 使用ライブラリ

```python
from lime.lime_tabular import LimeTabularExplainer

explainer = LimeTabularExplainer(
    X_train,
    feature_names=feature_names,
    class_names=class_names,
    discretize_continuous=True,  # 連続値を区間に離散化
    random_state=42,
)

# 個別予測の説明
exp = explainer.explain_instance(
    X_test[idx],
    model.predict_proba,
    num_features=10,    # 説明に使う特徴量の数
    num_samples=1000,   # 摂動サンプル数
)
```

### 3.2 本実験での設定

- **モデル**: RandomForest (100 estimators)
- **摂動サンプル数**: 個別説明 1000, グローバル集約 500
- **連続値の離散化**: 有効（四分位点で分割）
- **説明特徴量数**: 10（個別）/ 30（グローバル集約用）

## 4. 結果の読み方

### 4.1 個別説明 (`lime_sample_0.png`)

```
横棒グラフ:
- 各棒は特徴量の条件（例: "worst area > 1033.50"）
- 棒の長さ = 局所的な寄与の大きさ
- 緑: 予測クラス（benign）を支持する方向
- 赤: 反対クラス（malignant）方向

サンプル 0 の例:
  worst area > 1033.50         → -0.1376  (malignant方向)
  worst concave points > 0.16  → -0.1349  (malignant方向)
  → 面積が大きく凹凸が多い → 悪性と判断
```

### 4.2 グローバル集約 (`lime_global_importance.png`)

```
100サンプルの |LIME weight| を平均して特徴量重要度を算出。
個別説明の「統計的要約」として機能する。

注意: LIMEは本来ローカル手法であり、
グローバル集約は近似的なものに過ぎない。
```

## 5. 本実験の結果

### 個別予測の説明例

**サンプル 0（malignant, 正しく分類）:**

| 条件 | LIME weight | 意味 |
|------|------------|------|
| worst area > 1033.50 | -0.1376 | 面積が大きい → malignant |
| worst concave points > 0.16 | -0.1349 | 凹点が多い → malignant |
| worst radius > 18.55 | -0.1053 | 半径が大きい → malignant |

**サンプル 10（benign, 正しく分類）:**

| 条件 | LIME weight | 意味 |
|------|------------|------|
| 513.90 < worst area <= 683.40 | +0.0847 | 面積が中程度 → benign |
| 13.01 < worst radius <= 14.91 | +0.0661 | 半径が小さめ → benign |
| worst texture <= 21.09 | +0.0539 | テクスチャが滑らか → benign |

### グローバル集約 Top 5

| 順位 | 特徴量 | mean |LIME weight| |
|------|--------|---------------------|
| 1 | worst area | 0.0784 |
| 2 | worst concave points | 0.0683 |
| 3 | worst radius | 0.0593 |
| 4 | worst perimeter | 0.0505 |
| 5 | worst texture | 0.0319 |

## 6. SHAPとの比較

| 観点 | SHAP | LIME |
|------|------|------|
| 理論的基盤 | ゲーム理論（Shapley値） | 局所線形近似 |
| 説明の範囲 | グローバル + ローカル | ローカル（集約でグローバル近似） |
| 一貫性の保証 | あり（Efficiency公理） | なし |
| 安定性 | 決定的（TreeSHAP） | 確率的（実行ごとに変動） |
| 計算コスト | TreeSHAP: 低 / KernelSHAP: 高 | 中程度 |
| 適用範囲 | 全モデル | 全モデル |
| **本実験での相関** | — | **ρ = 0.904**（高い一致） |

## 7. 利点と限界

### 利点

- **完全にモデル非依存**: どんなブラックボックスにも適用可能
- **直感的**: 「この条件が予測を支持/反対」という形式
- **非技術者にも理解しやすい**: 条件ベースの説明
- **テキスト・画像にも拡張可能**: LIME for text, LIME for images

### 限界

- **不安定性**: 摂動のランダム性により実行ごとに結果が変動
- **近傍の定義が恣意的**: カーネル幅 $\sigma$ の選択が結果に影響
- **局所説明の限界**: グローバルな結論を出すには多数のサンプルが必要
- **離散化の影響**: 連続値の区間分割が結果を左右する
- **高次元で性能低下**: 特徴量が多いと摂動空間が広がりすぎる

## 8. 参考文献

- Ribeiro, M.T., Singh, S., & Guestrin, C. (2016). "'Why Should I Trust You?': Explaining the Predictions of Any Classifier." KDD 2016.
- Ribeiro, M.T., Singh, S., & Guestrin, C. (2018). "Anchors: High-Precision Model-Agnostic Explanations." AAAI 2018.
