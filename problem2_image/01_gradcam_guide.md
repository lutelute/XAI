# Grad-CAM (Gradient-weighted Class Activation Mapping) 解説書

## 1. 概要

Grad-CAMは2017年にSelvarajuらが提案した、CNN（畳み込みニューラルネットワーク）の判断根拠を**ヒートマップ**として可視化する手法である。元のCAM (Zhou et al., 2016) をGlobal Average Pooling (GAP) 層の制約なしに一般化したもの。

**核心的なアイデア**: ターゲットクラスの予測値に対する畳み込み層の勾配を計算し、各チャネルの重要度で加重平均した特徴マップをヒートマップとして可視化する。

```
入力画像 → [Conv1] → [Conv2] → ... → [FC] → 予測
                        ↑
                  ここの勾配を使って
                  ヒートマップを生成
```

## 2. 数学的定式化

### 2.1 アルゴリズム

ターゲットクラス $c$ に対するGrad-CAM:

**Step 1**: 勾配の計算

$$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}$$

- $y^c$: クラス $c$ のスコア（softmax前）
- $A^k$: $k$ 番目のチャネルの特徴マップ
- $\alpha_k^c$: チャネル $k$ のクラス $c$ に対する重要度
- $Z = W \times H$: 特徴マップの空間サイズ

**Step 2**: 重み付き結合 + ReLU

$$L_{Grad-CAM}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$

ReLUにより、ターゲットクラスに**正の影響**を与える領域のみを残す。

### 2.2 CAMとの比較

| | CAM | Grad-CAM |
|---|-----|---------|
| アーキテクチャ制約 | GAP層が必要 | なし |
| 重みの取得方法 | FC層の重み | 勾配のGAP |
| 適用可能なネットワーク | GAP付きCNNのみ | **任意のCNN** |
| 理論的関係 | — | CAMの一般化 |

### 2.3 Guided Grad-CAM

Grad-CAMの粗いヒートマップとGuided Backpropagationの細かいピクセル帰属を乗算して、高解像度の説明を得る手法:

$$L_{Guided}^c = L_{GuidedBP} \odot \text{upsample}(L_{Grad-CAM}^c)$$

## 3. 実装の詳細

### 3.1 フック機構

PyTorchのforward hook / backward hookを使って、中間層の活性化と勾配をキャプチャする:

```python
class GradCAM:
    def __init__(self, model, target_layer):
        # Forward hook: 活性化を保存
        target_layer.register_forward_hook(self._save_activation)
        # Backward hook: 勾配を保存
        target_layer.register_full_backward_hook(self._save_gradient)

    def generate(self, input_tensor, target_class):
        # 1. Forward pass
        output = self.model(input_tensor)

        # 2. Backward pass (ターゲットクラスのみ)
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot)

        # 3. チャネルごとの重みを計算 (GAP of gradients)
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)

        # 4. 重み付き結合 + ReLU
        cam = F.relu((weights * self.activations).sum(dim=1))

        # 5. 入力サイズにリサイズ
        cam = F.interpolate(cam, size=(28, 28), mode='bilinear')

        return cam / cam.max()  # 正規化
```

### 3.2 本実験での設定

- **モデル**: SimpleCNN (conv1: 32ch, conv2: 64ch, fc1: 128, fc2: 10)
- **ターゲット層**: conv2（最後の畳み込み層）
- **入力**: MNIST 28x28 グレースケール
- **特徴マップサイズ**: 14x14（conv2の出力）→ 28x28にアップサンプル

## 4. 結果の読み方

### 4.1 グリッド表示 (`gradcam_grid.png`)

```
20サンプルの Grad-CAM ヒートマップ:
- 背景: 元画像（グレースケール）
- オーバーレイ: Grad-CAM ヒートマップ（JETカラーマップ）
  - 赤/黄: モデルが強く注目している領域
  - 青/緑: あまり注目していない領域
- タイトル色:
  - 緑: 正しく分類
  - 赤: 誤分類

読み方:
- 数字 "7" → 横棒と縦棒の交差部分に注目
- 数字 "0" → 曲線の特徴的な部分に注目
- 数字 "1" → 縦の線全体に注目
```

### 4.2 クラス別 Grad-CAM (`gradcam_per_class.png`)

```
同一入力（数字 "7"）に対して、10クラスそれぞれの
Grad-CAM を生成。

読み方:
- Class 7 (正解): ストローク全体に均一な注目
- Class 1: 縦棒部分にのみ注目（"7"の縦部分 ≈ "1"）
- Class 9: 上部の曲がりに注目（"7"の横棒 ≈ "9"の上部）
- Class 3: ほとんど活性化なし（形状が異なるため）

→ モデルがクラスごとに異なる領域を見ていることがわかる
```

## 5. 本実験の結果

### 観察された注目パターン

| 数字 | Grad-CAMの注目領域 | 解釈 |
|------|-------------------|------|
| 0 | 曲線全体、特に上下の閉じ部分 | 閉じた曲線形状が特徴 |
| 1 | 縦線全体 | 単純な縦線パターン |
| 3 | 上下の弧の部分 | 2つの弧が特徴 |
| 7 | 横棒と縦棒の交差点 | 角度のある交差が特徴 |
| 8 | 上下の円が交差する中央部 | 2つの円の交差が特徴 |

### 空間解像度の限界

```
conv2 の特徴マップ: 14x14
入力画像: 28x28

→ 2倍のアップサンプリングが必要
→ 細かいストロークの区別は困難
→ MNISTの28x28画像には粗い

対策:
- より浅い層（conv1: 28x28）を使う → 高解像度だが意味的に浅い
- Guided Grad-CAM を使う → ピクセル精度を向上
```

## 6. Grad-CAMの変種

| 変種 | 特徴 |
|------|------|
| **Grad-CAM++** | 勾配の2次情報を使って重み付けを改善 |
| **Score-CAM** | 勾配を使わず、特徴マップをマスクとして使用 |
| **Eigen-CAM** | 特徴マップの主成分を使用 |
| **Layer-CAM** | 各層でのCAMを統合 |
| **Ablation-CAM** | 特徴マップチャネルの除去による影響を計測 |

## 7. 利点と限界

### 利点

- **高速**: 1回のforward + backward passで計算可能
- **直感的**: ヒートマップは非専門家にも理解しやすい
- **アーキテクチャ非依存**: 任意のCNNに適用可能（GAP不要）
- **クラス識別的**: 異なるクラスで異なるヒートマップ
- **実装が簡単**: PyTorchのフック機構で数十行

### 限界

- **空間解像度が低い**: 畳み込み層の解像度に依存
- **ReLUによる情報損失**: 負の寄与を無視する
- **単一層の情報のみ**: 選択した層に依存
- **定量的な比較が困難**: ヒートマップの強度に絶対的な意味がない
- **CNN以外には適用困難**: Transformerには Attention Rollout 等が必要

## 8. 参考文献

- Selvaraju, R.R. et al. (2017). "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." ICCV 2017.
- Zhou, B. et al. (2016). "Learning Deep Features for Discriminative Localization." CVPR 2016.
- Chattopadhay, A. et al. (2018). "Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks." WACV 2018.
