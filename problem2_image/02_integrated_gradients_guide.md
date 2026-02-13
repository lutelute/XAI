# Integrated Gradients 解説書

## 1. 概要

Integrated Gradients（IG）は2017年にSundararajanらが提案した、ディープニューラルネットワークの入力帰属手法である。**ベースライン**（参照入力）から実際の入力までの経路に沿って勾配を積分することで、各入力特徴の予測への寄与を算出する。

**核心的なアイデア**: 「黒画像（何もない状態）から実際の画像に徐々に変化させたとき、各ピクセルがモデルの予測をどれだけ変化させたか」を測定する。

```
ベースライン x'        →  →  →  →  →  →  →  →  入力 x
(黒画像, 0)                                    (実際の画像)
     ↓                                              ↓
  予測: ほぼ均等          ← 勾配を積分 →         予測: class 7
                    ∫ ∂f/∂x dt
```

## 2. 数学的定式化

### 2.1 Integrated Gradients の定義

入力 $x$ の $i$ 番目の特徴量に対するIG:

$$IG_i(x) = (x_i - x_i') \times \int_0^1 \frac{\partial F(x' + \alpha(x - x'))}{\partial x_i} \, d\alpha$$

- $x$: 入力
- $x'$: ベースライン（通常は黒画像 = ゼロベクトル）
- $\alpha$: 内挿パラメータ（0→1で $x'$ から $x$ に変化）
- $F$: モデルの出力関数

### 2.2 離散近似（台形公式）

実際には積分をステップ数 $m$ で離散近似する:

$$IG_i^{approx}(x) = (x_i - x_i') \times \frac{1}{m} \sum_{k=1}^{m} \frac{\partial F(x' + \frac{k}{m}(x - x'))}{\partial x_i}$$

### 2.3 公理的正当化

IGは以下の2つの公理を**同時に満たす唯一の帰属手法**であることが証明されている:

| 公理 | 定義 | 意味 |
|------|------|------|
| **Sensitivity（感度）** | $x_i \neq x_i'$ かつ $F(x) \neq F(x')$ なら $IG_i \neq 0$ | 予測を変える特徴量には非ゼロの帰属値 |
| **Implementation Invariance（実装不変性）** | 同じ関数を計算するネットワークは同じ帰属値 | ネットワークの内部実装に依存しない |

### 2.4 Completeness（完全性）

$$\sum_{i=1}^{n} IG_i(x) = F(x) - F(x')$$

全IG値の合計は、予測値とベースライン予測値の差に等しい。これは帰属が「正確」であることの保証。

## 3. 実装の詳細

### 3.1 Captumライブラリ

```python
from captum.attr import IntegratedGradients, NoiseTunnel

ig = IntegratedGradients(model)

# 基本的なIG
attribution = ig.attribute(
    input_tensor,
    baselines=torch.zeros_like(input_tensor),  # 黒画像
    target=predicted_class,
    n_steps=50,                                  # 積分ステップ数
)

# Convergence delta（品質指標）
attribution, delta = ig.attribute(
    input_tensor,
    baselines=baseline,
    target=target,
    n_steps=200,
    return_convergence_delta=True,
)
# delta → 0 に近いほど近似精度が高い

# SmoothGrad (IG + ノイズ平均)
nt = NoiseTunnel(ig)
attribution_sg = nt.attribute(
    input_tensor,
    nt_samples=10,         # ノイズサンプル数
    nt_type="smoothgrad",  # 平均ノイズ
    baselines=baseline,
    target=target,
    n_steps=20,
)
```

### 3.2 本実験での設定

- **モデル**: SimpleCNN (PyTorch)
- **ベースライン**: 黒画像 (all zeros)
- **積分ステップ数**: 50 (通常), 200 (convergence delta計算時)
- **SmoothGradサンプル数**: 10

## 4. 結果の読み方

### 4.1 IG + SmoothGrad グリッド (`integrated_gradients_grid.png`)

```
3列構成:
1列目: 元画像（グレースケール）
2列目: Integrated Gradients
3列目: SmoothGrad（IG + ノイズ平均）

カラーマップ (seismic):
- 赤: 正の帰属（予測クラスを支持するピクセル）
- 青: 負の帰属（予測クラスに反対するピクセル）
- 白: 帰属なし（予測に影響しないピクセル）

IGの特徴:
- ストロークのエッジに強い正の帰属（赤）
- 背景は帰属がほぼゼロ
- ノイズが多い（勾配ベースの特性）

SmoothGradの特徴:
- IGよりも滑らかで見やすい
- ノイズが平均化されている
- ストロークの構造がより明確
```

### 4.2 クラス別帰属 (`ig_per_class.png`)

```
同一入力（数字 "7"）に対して、10クラスそれぞれのIGを計算。

Class 7 (正解, p=1.000):
  - ストローク全体に正の帰属（赤）
  - 背景に弱い負の帰属（青）

Class 1 (p≈0):
  - 縦棒部分に弱い正の帰属
  - 横棒部分に負の帰属（"1"にはない横棒 → 反対）

Class 2 (p≈0):
  - 下部の角に弱い正の帰属
  - "2"の下部のカーブに類似する部分を探している
```

### 4.3 Convergence Delta

```
本実験: delta = -0.004887

解釈:
  Completeness公理によれば、
  sum(IG) = F(x) - F(x') であるべき。

  delta = sum(IG) - (F(x) - F(x'))

  |delta| が小さいほど積分の近似精度が高い。
  今回は |0.005| < 0.01 → 十分な精度。

  n_steps を増やすと delta は 0 に近づく。
```

## 5. ベースラインの選択

IGの結果はベースラインの選択に大きく依存する。

| ベースライン | 特徴 | 適用場面 |
|------------|------|---------|
| **黒画像 (zeros)** | 最も一般的 | 本実験で使用 |
| **白画像 (ones)** | 暗いピクセルが重要な場合 | 暗い領域に特徴がある画像 |
| **ランダムノイズ** | 複数回の平均を取る | 単一ベースラインの偏りを避ける |
| **ぼかし画像** | 構造を保ちつつ詳細を除去 | 自然画像 |
| **データ分布からサンプル** | Expected Gradients | 理論的に最も正当 |

```
注意: ベースラインが変わると帰属値も変わる。
「何を "無" とするか」が "寄与" の意味を決定する。
```

## 6. Grad-CAMとの比較

| 観点 | Grad-CAM | Integrated Gradients |
|------|---------|---------------------|
| 粒度 | 領域レベル（粗い） | **ピクセルレベル（細かい）** |
| 理論的保証 | なし | **Completeness, Sensitivity** |
| 計算コスト | 低（1回のforward+backward） | 中（n_steps回のforward+backward） |
| ノイズ | 少ない | 多い（SmoothGradで改善可能） |
| ターゲット層 | 畳み込み層を指定 | 不要（入力に対して直接計算） |
| 適用可能モデル | CNNのみ | **任意のNN**（MLP, RNN, Transformer等） |

## 7. SmoothGrad と関連手法

### SmoothGrad

$$\hat{M}(x) = \frac{1}{n}\sum_{i=1}^{n} M(x + \mathcal{N}(0, \sigma^2))$$

入力にガウスノイズを加え、複数回の帰属値を平均する。勾配ベースの手法に共通するノイズを低減。

### 関連する帰属手法

| 手法 | 特徴 |
|------|------|
| Vanilla Gradients | 単純な勾配。ノイズが多い |
| Gradient × Input | 勾配 × 入力値。Sensitivity不満足 |
| **Integrated Gradients** | 経路積分。理論保証あり |
| DeepLIFT | 差分ベース。IGの近似 |
| SHAP (DeepSHAP) | DeepLIFT + Shapley値 |

## 8. 利点と限界

### 利点

- **公理的保証**: Completeness と Sensitivity を同時に満たす唯一の手法
- **モデル非依存（NN内）**: CNN, RNN, Transformer 等すべてに適用可能
- **ピクセルレベルの帰属**: 高解像度の説明
- **Convergence delta**: 近似品質を定量的に評価可能
- **ベースラインの概念**: 「何もない状態」からの寄与という直感的な解釈

### 限界

- **計算コスト**: n_steps回の前向き+逆向き計算（Grad-CAMの50-200倍）
- **ノイズが多い**: SmoothGrad等の後処理が必要
- **ベースライン依存**: ベースラインの選択が結果を左右する
- **負の帰属の解釈**: 「反対のクラスを支持」の意味が直感的でない場合がある
- **経路の選択**: 直線経路以外も理論的には可能だが、実用上は直線が標準

## 9. 参考文献

- Sundararajan, M., Taly, A., & Yan, Q. (2017). "Axiomatic Attribution for Deep Networks." ICML 2017.
- Smilkov, D. et al. (2017). "SmoothGrad: removing noise by adding noise." ICML Workshop.
- Erion, G. et al. (2021). "Improving performance of deep learning models with axiomatic attribution priors and expected gradients." Nature Machine Intelligence.
