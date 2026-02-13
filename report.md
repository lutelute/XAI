# XAI (Explainable AI) 手法の実装・比較報告書

## 1. 概要

本報告書では、**説明可能AI（XAI: Explainable Artificial Intelligence）**の主要手法を2つの問題設定に対して実装・実行し、同一問題に対する異なるアプローチを比較分析した結果をまとめる。

### 実験構成

| 問題 | データセット | モデル | XAI手法 |
|------|------------|--------|---------|
| Problem 1: 表形式データ分類 | Breast Cancer Wisconsin (569サンプル, 30特徴量) | RandomForest, GradientBoosting | SHAP, LIME, Permutation Importance, PDP/ICE, Tree Feature Importance |
| Problem 2: 画像分類 | MNIST (60,000 + 10,000, 28x28) | CNN (2-layer Conv + 2-layer FC) | Grad-CAM, Integrated Gradients, Occlusion Sensitivity |

---

## 2. Problem 1: 表形式データの分類（乳がん診断）

### 2.1 モデル性能

| モデル | Accuracy | Precision (malignant) | Recall (malignant) |
|--------|----------|----------------------|-------------------|
| RandomForest | **95.6%** | 0.95 | 0.93 |
| GradientBoosting | **95.6%** | 0.97 | 0.90 |

### 2.2 XAI手法の詳細分析

#### 2.2.1 SHAP (SHapley Additive exPlanations)

**原理**: ゲーム理論のShapley値に基づき、各特徴量の予測への貢献度を公平に分配する。TreeSHAPアルゴリズムにより木構造モデルに対して高速に計算可能。

**結果**:

特徴量重要度 Top 5 (mean |SHAP|):

| 順位 | 特徴量 | mean |SHAP| |
|------|--------|-------------|
| 1 | worst area | 0.0669 |
| 2 | worst concave points | 0.0630 |
| 3 | worst radius | 0.0487 |
| 4 | worst perimeter | 0.0454 |
| 5 | mean concave points | 0.0414 |

**生成図**:
- `shap_summary_beeswarm.png` - Beeswarm plot: 各特徴量のSHAP値分布と特徴量値の関係
- `shap_summary_bar.png` - 特徴量重要度のバープロット
- `shap_waterfall_sample0.png` - 個別予測のWaterfall plot（サンプル0: malignant, 正解）
- `shap_dependence_top.png` - worst areaのSHAP dependence plot

**考察**: SHAPは最も理論的に堅牢な手法であり、グローバル（全体的傾向）とローカル（個別予測）の両方の説明を統一的に提供する。worst area とworst concave pointsが最も重要であり、腫瘍の大きさと形状の不規則性が診断に決定的な役割を果たすことが示された。

#### 2.2.2 LIME (Local Interpretable Model-agnostic Explanations)

**原理**: 入力サンプル周辺で摂動データを生成し、局所的に線形モデルで近似することで個別予測を説明する。

**結果**:

グローバル集約 Top 5 (100サンプルの平均 |LIME weight|):

| 順位 | 特徴量 | mean |LIME weight| |
|------|--------|---------------------|
| 1 | worst area | 0.0784 |
| 2 | worst concave points | 0.0683 |
| 3 | worst radius | 0.0593 |
| 4 | worst perimeter | 0.0505 |
| 5 | worst texture | 0.0319 |

**生成図**:
- `lime_sample_0.png`, `lime_sample_10.png`, `lime_sample_50.png` - 個別予測の説明
- `lime_global_importance.png` - 100サンプル集約のグローバル重要度

**考察**: LIMEはSHAPと同様にworst areaとworst concave pointsを上位に挙げており、両手法間で高い一貫性が確認された（Spearman相関 = 0.904）。ただしLIMEはサンプリングに基づく近似のため、実行ごとに結果が若干変動する。

#### 2.2.3 Permutation Importance

**原理**: 特徴量の値をランダムにシャッフルし、モデル性能（accuracy）の低下量で重要度を測定する。

**結果** (RandomForest):

| 順位 | 特徴量 | Accuracy低下 |
|------|--------|-------------|
| 1 | worst area | 0.0108 ± 0.0123 |
| 2 | compactness error | 0.0073 ± 0.0033 |
| 3 | mean concave points | 0.0073 ± 0.0068 |
| 4 | mean smoothness | 0.0061 ± 0.0040 |
| 5 | worst concave points | 0.0056 ± 0.0097 |

**生成図**:
- `permutation_importance.png` - RF vs GB の比較
- `permutation_importance_boxplot.png` - 30回繰り返しの分布

**考察**: Permutation Importanceは他の手法と比べてランキングの差異が大きい（SHAPとのSpearman相関 = 0.360）。これは特徴量間の相関が高い場合にシャッフルの効果が他の特徴量に吸収されるためと考えられる。worst radiusが15位、worst perimeterが27位と大幅に低いのは、これらがworst areaと強く相関しているためである。

#### 2.2.4 Partial Dependence Plot (PDP) & ICE

**原理**: 特徴量の値を変化させたときの予測値の平均的変化（PDP）と個別サンプルの応答（ICE: Individual Conditional Expectation）を可視化する。

**生成図**:
- `pdp_ice_top6.png` - 上位6特徴量の1D PDP + ICE
- `pdp_2d_interaction.png` - worst radius × worst perimeter の2D PDP
- `tree_feature_importance.png` - GBの組み込み特徴量重要度

**考察**: PDPにより、worst radiusが約16を超えるとmalignantの予測確率が急激に上昇することが確認された。ICEプロットでは多くのサンプルが同様の傾向を示しつつも、一部のサンプルで異なる応答があることが明らかになった。

### 2.3 手法間の比較

#### ランキング比較（Top 10 by SHAP）

| Feature | SHAP | LIME | Permutation | Tree(RF) | Tree(GB) |
|---------|------|------|-------------|----------|----------|
| worst area | 1 | 1 | 1 | 1 | 7 |
| worst concave points | 2 | 2 | 5 | 2 | 3 |
| worst radius | 3 | 3 | 15 | 3 | 1 |
| worst perimeter | 4 | 4 | 27 | 5 | 2 |
| mean concave points | 5 | 6 | 3 | 4 | 5 |

#### Spearman ランキング相関

| | SHAP | LIME | Permutation | Tree(RF) | Tree(GB) |
|---|------|------|-------------|----------|----------|
| **SHAP** | 1.000 | **0.904** | 0.360 | **0.974** | 0.604 |
| **LIME** | 0.904 | 1.000 | 0.398 | 0.905 | 0.598 |
| **Permutation** | 0.360 | 0.398 | 1.000 | 0.403 | 0.026 |
| **Tree(RF)** | 0.974 | 0.905 | 0.403 | 1.000 | 0.543 |
| **Tree(GB)** | 0.604 | 0.598 | 0.026 | 0.543 | 1.000 |

**主要な知見**:
1. **SHAP と Tree(RF) のランキングは非常に高い相関**（ρ = 0.974）: TreeSHAPは木の分岐構造を利用するため、組み込み重要度と整合的
2. **SHAP と LIME も高い相関**（ρ = 0.904）: 異なるアプローチながら、特に上位特徴量では一致
3. **Permutation Importance は他の手法と低い相関**: 特徴量間の相関が結果を歪めている
4. **RF と GB の組み込み重要度は中程度の相関**（ρ = 0.543）: アルゴリズムの違いが重要度に影響

---

## 3. Problem 2: 画像分類（MNIST手書き数字認識）

### 3.1 モデル性能

| モデル | Test Accuracy |
|--------|--------------|
| SimpleCNN (2Conv + 2FC) | **99.33%** |

### 3.2 XAI手法の詳細分析

#### 3.2.1 Grad-CAM (Gradient-weighted Class Activation Mapping)

**原理**: ターゲットクラスに対する畳み込み層の特徴マップの勾配を計算し、各チャネルの重要度で加重平均したヒートマップを生成する。

**生成図**:
- `gradcam_grid.png` - 20サンプルのGrad-CAM可視化
- `gradcam_per_class.png` - 1サンプルに対する全10クラスのGrad-CAM

**考察**: conv2層でのGrad-CAMは、数字の特徴的な領域（例: "7"の横棒、"0"の曲線部分）にハイライトが集中した。しかしMNISTの28x28画像では畳み込み層の空間解像度が14x14と粗いため、Grad-CAMの空間的な粒度は限定的である。クラス別のGrad-CAMでは、正解クラスで最も強い活性が観察される一方、類似クラス（"7"と"1"など）でも部分的に活性化が見られた。

#### 3.2.2 Integrated Gradients

**原理**: ベースライン（黒画像）から実際の入力までの経路に沿って勾配を積分し、各ピクセルの予測への寄与度を算出する。

**理論的保証**:
- **Completeness**: 全ピクセルの帰属値の合計 = 予測値 - ベースライン予測値
- **Sensitivity**: 予測を変える唯一の特徴量には非ゼロの帰属値が割り当てられる

**結果**:
- Convergence delta: -0.004887 (0に近いほど積分近似の精度が高い)

**生成図**:
- `integrated_gradients_grid.png` - 8サンプル × (元画像, IG, SmoothGrad)
- `ig_per_class.png` - 1サンプルのクラス別帰属マップ

**考察**: IGはGrad-CAMよりピクセルレベルの細かい帰属を提供し、数字のストローク部分に正確に帰属が集中した。SmoothGrad（IGにノイズを加えた平均）を適用することで、帰属マップのノイズが低減され、より滑らかで解釈しやすい結果が得られた。正の寄与（赤）はそのクラスを支持するピクセル、負の寄与（青）は反対するピクセルを示す。

#### 3.2.3 Occlusion Sensitivity

**原理**: スライディングウィンドウで画像の一部を遮蔽し、予測確率の変化量から各領域の重要度を推定する。

**生成図**:
- `occlusion_window_comparison.png` - ウィンドウサイズ3x3, 5x5, 7x7の比較
- `occlusion_grid.png` - 20サンプルのOcclusion Map (5x5)
- `occlusion_comparison.png` - 元画像との比較

**考察**: 遮蔽ウィンドウのサイズが結果に大きく影響する。3x3では細かすぎてノイズが多く、7x7ではぼやけた結果となる。5x5が本データセットには適切であった。勾配を使わないため完全にモデル非依存だが、計算コストが最も高い（各位置での前向き計算が必要）。

### 3.3 画像XAI手法の比較

| 手法 | 粒度 | 計算コスト | 勾配必要 | 理論的保証 | 特徴 |
|------|------|-----------|---------|-----------|------|
| **Grad-CAM** | 領域（低解像度） | 低 | Yes | No | 高速、空間的な注目領域の把握に最適 |
| **Integrated Gradients** | ピクセル（高解像度） | 中 | Yes | Yes (Completeness) | 理論的に堅牢、微細な帰属が可能 |
| **Occlusion** | パッチ（ウィンドウ依存） | 高 | No | No | 直感的、モデル非依存、計算コスト大 |

**統合比較図**: `image_xai_comparison.png` で8サンプルに対する3手法の結果を並列表示。

---

## 4. 総合考察

### 4.1 XAI手法の選択指針

| 目的 | 推奨手法 | 理由 |
|------|---------|------|
| 特徴量の全体的な重要度把握 | SHAP (TreeSHAP) | 理論的一貫性、グローバル/ローカル両対応 |
| 個別予測の説明（表形式） | LIME または SHAP Waterfall | 直感的で非技術者にも理解しやすい |
| 特徴量と予測の関数的関係 | PDP/ICE | 非線形な応答を可視化可能 |
| CNNの注目領域把握 | Grad-CAM | 高速で直感的 |
| ピクセルレベルの帰属 | Integrated Gradients | 理論的保証あり、高精度 |
| モデル非依存の画像説明 | Occlusion | 任意のモデルに適用可能 |

### 4.2 手法間の一致と不一致

- **一致**: SHAP, LIME, Tree Feature Importanceは上位特徴量で高い一致を示した（worst area, worst concave pointsが常にTop 5）
- **不一致**: Permutation Importanceは特徴量間の多重共線性の影響を受け、他の手法と大きく乖離した
- **教訓**: 単一のXAI手法に依存せず、複数の手法を組み合わせることで信頼性の高い解釈が得られる

### 4.3 注意すべき限界

1. **XAIの説明は近似である**: どの手法もモデルの真の推論過程を完全には再現しない
2. **相関した特徴量の扱い**: Permutation Importance等はmulticollinearityに弱い
3. **ハイパーパラメータへの依存**: LIMEのサンプル数、Occlusionのウィンドウサイズ、IGのステップ数等が結果に影響する
4. **局所説明 vs グローバル説明**: LIMEは個別予測の説明に特化しており、グローバルな結論を出すには多数のサンプルの集約が必要

---

## 5. ファイル構成

```
XAI/
├── requirements.txt
├── report.md                            # 本報告書
├── problem1_tabular/                    # 表形式データ（乳がん分類）
│   ├── 00_train_model.py                # モデル学習 (RF + GB)
│   ├── 01_shap_analysis.py              # SHAP分析
│   ├── 02_lime_analysis.py              # LIME分析
│   ├── 03_permutation_importance.py     # Permutation Importance
│   ├── 04_pdp_analysis.py               # PDP/ICE + Tree Feature Importance
│   ├── 05_comparison.py                 # 全手法のランキング比較
│   └── results/
│       ├── shap_summary_beeswarm.png    # SHAP Beeswarm plot
│       ├── shap_summary_bar.png         # SHAP バープロット
│       ├── shap_waterfall_sample0.png   # SHAP Waterfall（個別予測）
│       ├── shap_dependence_top.png      # SHAP Dependence plot
│       ├── lime_sample_*.png            # LIME 個別説明
│       ├── lime_global_importance.png   # LIME グローバル重要度
│       ├── permutation_importance.png   # Permutation Importance (RF vs GB)
│       ├── permutation_importance_boxplot.png
│       ├── pdp_ice_top6.png             # PDP + ICE (上位6特徴量)
│       ├── pdp_2d_interaction.png       # 2D PDP (交互作用)
│       ├── tree_feature_importance.png  # GB組み込み重要度
│       ├── comparison_bar.png           # 全手法の正規化重要度比較
│       └── comparison_correlation.png   # Spearman相関ヒートマップ
└── problem2_image/                      # 画像データ（MNIST）
    ├── 00_train_cnn.py                  # CNN学習
    ├── train_cnn_utils.py               # モデル定義・読込ユーティリティ
    ├── 01_gradcam.py                    # Grad-CAM
    ├── 02_integrated_gradients.py       # Integrated Gradients + SmoothGrad
    ├── 03_occlusion.py                  # Occlusion Sensitivity
    ├── 04_comparison.py                 # 3手法の統合比較
    └── results/
        ├── gradcam_grid.png             # Grad-CAM 20サンプル
        ├── gradcam_per_class.png        # クラス別Grad-CAM
        ├── integrated_gradients_grid.png # IG + SmoothGrad 8サンプル
        ├── ig_per_class.png             # クラス別IG
        ├── occlusion_window_comparison.png # ウィンドウサイズ比較
        ├── occlusion_grid.png           # Occlusion 20サンプル
        ├── occlusion_comparison.png     # 元画像との比較
        └── image_xai_comparison.png     # 3手法統合比較
```

## 6. 再現手順

```bash
# 依存パッケージのインストール
pip install -r requirements.txt

# Problem 1: 表形式データ（順番に実行）
python problem1_tabular/00_train_model.py
python problem1_tabular/01_shap_analysis.py
python problem1_tabular/02_lime_analysis.py
python problem1_tabular/03_permutation_importance.py
python problem1_tabular/04_pdp_analysis.py
python problem1_tabular/05_comparison.py

# Problem 2: 画像データ（順番に実行）
python problem2_image/00_train_cnn.py
python problem2_image/01_gradcam.py
python problem2_image/02_integrated_gradients.py
python problem2_image/03_occlusion.py
python problem2_image/04_comparison.py
```

## 7. 参考文献

- Lundberg, S.M. & Lee, S.I. (2017). "A Unified Approach to Interpreting Model Predictions." NeurIPS.
- Ribeiro, M.T. et al. (2016). "Why Should I Trust You?: Explaining the Predictions of Any Classifier." KDD.
- Selvaraju, R.R. et al. (2017). "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." ICCV.
- Sundararajan, M. et al. (2017). "Axiomatic Attribution for Deep Networks." ICML.
- Zeiler, M.D. & Fergus, R. (2014). "Visualizing and Understanding Convolutional Networks." ECCV.
