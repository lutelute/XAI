# Occlusion Sensitivity 解説書

## 1. 概要

Occlusion Sensitivity（遮蔽感度分析）は2014年にZeiler & Fergusが提案した、CNNの判断根拠を可視化する最も**直感的な**手法である。入力画像の一部を**遮蔽（マスク）**し、予測の変化を観察することで、各領域の重要度をマッピングする。

**核心的なアイデア**: 「その部分を隠したら予測が変わるか？」という人間の自然な思考プロセスをそのまま実装したもの。

```
元の予測: "7" (p=0.99)

横棒を隠す → "1" (p=0.80) → 横棒は重要！
背景を隠す → "7" (p=0.99) → 背景は無関係
縦棒を隠す → "?" (p=0.50) → 縦棒も重要！
```

## 2. 数学的定式化

### 2.1 アルゴリズム

```
入力: モデル f, 入力画像 x, ウィンドウサイズ (w, h), ストライド s

1. 元の予測確率を計算: p = f(x)[target_class]
2. 各位置 (i, j) について:
   a. 遮蔽マスク m_{ij} を作成:
      x の (i, j) を中心に (w, h) 領域をベースライン値に置換
   b. 遮蔽後の予測: p_{ij} = f(x ⊙ m_{ij})[target_class]
   c. 感度マップ: S_{ij} = p - p_{ij}
3. S を可視化（S > 0: その領域が重要、S < 0: その領域が邪魔）
```

### 2.2 パラメータ

| パラメータ | 意味 | 本実験の値 |
|-----------|------|-----------|
| window size | 遮蔽パッチのサイズ | 3x3, 5x5, 7x7 |
| stride | パッチの移動間隔 | 1, 2, 3 |
| baseline | 遮蔽部分の置換値 | 0（黒） |

### 2.3 計算量

$$\text{前向き計算回数} = \prod_{d} \left\lfloor \frac{\text{input\_size}_d - \text{window\_size}_d}{\text{stride}_d} + 1 \right\rfloor$$

MNIST (28x28) で window=5x5, stride=1 の場合:

$$24 \times 24 = 576 \text{ 回の前向き計算}$$

ImageNet (224x224) で window=16x16, stride=8 の場合:

$$27 \times 27 = 729 \text{ 回の前向き計算}$$

## 3. 実装の詳細

### 3.1 Captumライブラリ

```python
from captum.attr import Occlusion

occ = Occlusion(model)

attribution = occ.attribute(
    input_tensor,                          # (1, 1, 28, 28)
    strides=(1, 2, 2),                     # (C, H, W)
    sliding_window_shapes=(1, 5, 5),       # (C, H, W)
    baselines=0,                           # 遮蔽値（0=黒）
    target=predicted_class,
)
```

### 3.2 手動実装（原理の理解用）

```python
def occlusion_sensitivity(model, image, target, window=5, stride=1):
    _, C, H, W = image.shape
    sensitivity_map = torch.zeros(H, W)

    # 元の予測確率
    base_prob = model(image).softmax(dim=1)[0, target].item()

    for i in range(0, H - window + 1, stride):
        for j in range(0, W - window + 1, stride):
            # 画像をコピーして一部を遮蔽
            occluded = image.clone()
            occluded[:, :, i:i+window, j:j+window] = 0

            # 遮蔽後の予測確率
            occ_prob = model(occluded).softmax(dim=1)[0, target].item()

            # 感度 = 元の確率 - 遮蔽後の確率
            sensitivity_map[i:i+window, j:j+window] += base_prob - occ_prob

    return sensitivity_map
```

## 4. 結果の読み方

### 4.1 ウィンドウサイズ比較 (`occlusion_window_comparison.png`)

```
4列: 元画像, 3x3, 5x5, 7x7

カラーマップ (seismic):
- 赤: 遮蔽すると予測確率が低下する領域（重要）
- 青: 遮蔽すると予測確率が上昇する領域（邪魔、またはconfusing）
- 白: 遮蔽しても予測が変わらない領域

ウィンドウサイズの影響:
- 3x3: 高解像度だがノイズが多い
       個々のピクセルの影響を細かく見られる
- 5x5: バランスが良い（推奨）
       ストロークの各部分の重要度が明確
- 7x7: 低解像度だが安定
       大まかな注目領域がわかる
       28x28 の画像では粗すぎる可能性
```

### 4.2 20サンプルグリッド (`occlusion_grid.png`)

```
各サンプルのOcclusion Map (5x5 window):
- 数字のストローク部分 → 赤（隠すと予測が変わる = 重要）
- 背景 → 白（隠しても影響なし）
- 数字の特徴的部分 → より強い赤
  例: "4" の交差部分、"8" の中央のくびれ
```

### 4.3 元画像との比較 (`occlusion_comparison.png`)

```
上段: 元画像
下段: Occlusion Map

直接比較することで:
- モデルが本当にストロークを見ているか確認
- 背景のアーティファクトに依存していないか検証
- 予想外の注目領域がないかチェック
```

## 5. 本実験の結果

### ウィンドウサイズによる結果の変化

| ウィンドウ | ストライド | 解像度 | ノイズ | 計算コスト | 推奨度 |
|-----------|-----------|--------|--------|-----------|--------|
| 3x3 | 1 | 高 | 多い | 高 | 研究向け |
| **5x5** | **2** | **中** | **適度** | **中** | **推奨** |
| 7x7 | 3 | 低 | 少ない | 低 | 粗い概観 |

### 観察された注目パターン

数字 "7" (サンプル 0):
- **横棒**: 最も高い感度（遮蔽で "1" と混同される可能性）
- **縦棒の上部**: 高い感度
- **縦棒の下部**: 中程度の感度
- **背景**: ほぼゼロ

## 6. ベースライン値の影響

遮蔽部分に何を置くかで結果が変わる:

| ベースライン | 特徴 | 注意点 |
|------------|------|--------|
| **0（黒）** | 最も一般的 | MNIST では背景 = 黒なので自然 |
| **平均値** | データの平均ピクセル値 | 自然画像で推奨 |
| **グレー (0.5)** | 中間値 | ニュートラルな遮蔽 |
| **ランダムノイズ** | 確率的 | 複数回の平均が必要 |
| **ぼかし** | 局所平均 | エッジ情報のみを除去 |

```
MNIST の場合:
- 背景 = 0（黒）、ストローク = 1（白）
- baseline = 0 は「背景で置き換える」ことに相当
- これが最も自然な選択
```

## 7. 他手法との比較

| 観点 | Occlusion | Grad-CAM | Integrated Gradients |
|------|----------|---------|---------------------|
| 原理 | 遮蔽→予測変化 | 勾配の加重平均 | 経路積分 |
| 勾配の必要性 | **不要** | 必要 | 必要 |
| モデル依存性 | **完全に非依存** | CNN限定 | NN全般 |
| 粒度 | ウィンドウ依存 | 層の解像度依存 | ピクセル |
| 計算コスト | **高い** | 低い | 中程度 |
| 理論的保証 | なし | なし | あり |
| ハイパラ | ウィンドウ, ストライド, baseline | ターゲット層 | ステップ数, baseline |
| 直感性 | **最も高い** | 高い | 中程度 |

### 3手法の適材適所

```
「とりあえず何が起きてるか見たい」 → Grad-CAM（高速）
「厳密なピクセル帰属が欲しい」 → Integrated Gradients
「勾配に頼らず検証したい」 → Occlusion Sensitivity
「論文用にちゃんとした根拠が欲しい」 → Integrated Gradients
「非技術者に見せたい」 → Grad-CAM or Occlusion
```

## 8. 利点と限界

### 利点

- **最も直感的**: 「隠したら変わるか」は誰でも理解できる
- **完全にモデル非依存**: 勾配、内部構造、一切不要。predict関数のみで動作
- **任意のモデルに適用**: CNN, Transformer, 古典ML、すべてOK
- **堅牢**: 勾配の飽和やノイズの影響を受けない
- **検証手段**: 勾配ベース手法の結果を独立に検証できる

### 限界

- **計算コストが高い**: 各位置での前向き計算が必要（大画像で深刻）
- **ウィンドウサイズに依存**: 小さすぎ→ノイズ、大きすぎ→ぼやけ
- **境界効果**: ウィンドウがオブジェクトの境界をまたぐとき不正確
- **文脈の喪失**: 遮蔽は局所的な破壊であり、グローバルな文脈変化を見ない
- **ベースライン依存**: 遮蔽値の選択が結果に影響
- **高解像度画像では非現実的**: ImageNet (224x224) で stride=1 は100万回以上の推論

## 9. 計算コスト削減の工夫

```
1. ストライドを大きくする（stride=2,4）→ 4-16倍高速化
2. 多段解像度: 粗いグリッド → 重要領域のみ細かく
3. バッチ処理: 複数の遮蔽パターンをまとめてGPUで推論
4. 近似手法: RISE (Randomized Input Sampling) → ランダムマスクで近似
```

## 10. 参考文献

- Zeiler, M.D. & Fergus, R. (2014). "Visualizing and Understanding Convolutional Networks." ECCV 2014.
- Petsiuk, V., Das, A., & Saenko, K. (2018). "RISE: Randomized Input Sampling for Explanation of Black-box Models." BMVC 2018.
