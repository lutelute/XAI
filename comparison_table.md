# XAI手法 統一比較表

## 1. 全7手法の一覧比較

### 1.1 基本特性

| 手法 | 提案年 | 提案者 | 対象データ | 対象モデル | 説明の種類 |
|------|--------|--------|-----------|-----------|-----------|
| **SHAP** | 2017 | Lundberg & Lee | 表形式, 画像, テキスト | 全モデル (TreeSHAP: 木構造) | グローバル + ローカル |
| **LIME** | 2016 | Ribeiro et al. | 表形式, 画像, テキスト | 全モデル | ローカル (集約でグローバル近似) |
| **Permutation Importance** | 2001 | Breiman | 表形式 | 全モデル | グローバル |
| **PDP / ICE** | 2001 / 2015 | Friedman / Goldstein | 表形式 | 全モデル | グローバル (ICEは個別) |
| **Grad-CAM** | 2017 | Selvaraju et al. | 画像 | CNN限定 | ローカル |
| **Integrated Gradients** | 2017 | Sundararajan et al. | 画像, 表形式, テキスト | 微分可能モデル (NN) | ローカル |
| **Occlusion Sensitivity** | 2014 | Zeiler & Fergus | 画像 | 全モデル | ローカル |

### 1.2 技術的特性

| 手法 | 勾配必要 | 内部アクセス | 粒度 | 正負の帰属 | 理論的保証 |
|------|---------|------------|------|-----------|-----------|
| **SHAP** | 不要 (TreeSHAP) / 要 (DeepSHAP) | TreeSHAP: 要 / KernelSHAP: 不要 | 特徴量 | あり | Efficiency, Symmetry, Dummy, Additivity |
| **LIME** | 不要 | 不要 (predict関数のみ) | 特徴量 | あり | なし |
| **Permutation Importance** | 不要 | 不要 (predict関数のみ) | 特徴量 | なし (絶対値のみ) | なし |
| **PDP / ICE** | 不要 | 不要 (predict関数のみ) | 特徴量 | あり (応答の方向) | なし (独立性仮定) |
| **Grad-CAM** | **要** | **要** (中間層フック) | 領域 (低解像度) | 正のみ (ReLU) | なし |
| **Integrated Gradients** | **要** | **要** (勾配計算) | ピクセル (高解像度) | あり | **Completeness, Sensitivity** |
| **Occlusion Sensitivity** | 不要 | 不要 (predict関数のみ) | パッチ (ウィンドウ依存) | あり | なし |

### 1.3 計算コスト

| 手法 | 計算量 (概算) | 1サンプルの所要時間 | バッチ処理 | GPU活用 |
|------|-------------|-------------------|-----------|---------|
| **SHAP (TreeSHAP)** | $O(TLD^2)$ | ~ms | 容易 | 不要 |
| **SHAP (KernelSHAP)** | $O(2^M \cdot N)$ 近似 | ~秒 | 可能 | 可能 |
| **LIME** | $O(N_{perturb} \cdot T_{predict})$ | ~秒 | 可能 | 可能 |
| **Permutation Importance** | $O(M \cdot K \cdot N)$ | ~秒 (全テスト) | — | 可能 |
| **PDP / ICE** | $O(G \cdot N)$ per feature | ~秒 (全テスト) | — | 可能 |
| **Grad-CAM** | $O(1 \times \text{fwd+bwd})$ | **~ms** | 容易 | 効果大 |
| **Integrated Gradients** | $O(S \times \text{fwd+bwd})$ | ~100ms | 可能 | 効果大 |
| **Occlusion Sensitivity** | $O(P \times \text{fwd})$ | **~秒〜分** | バッチ化推奨 | 効果大 |

> $T$=木の数, $L$=葉数, $D$=深さ, $M$=特徴量数, $N$=サンプル数, $K$=繰り返し数, $G$=グリッド点数, $S$=積分ステップ数, $P$=パッチ位置数

---

## 2. 問題別の適用結果

### 2.1 Problem 1: 表形式データ（乳がん分類）

#### モデル性能

| モデル | Accuracy | Precision (malignant) | Recall (malignant) |
|--------|----------|----------------------|-------------------|
| RandomForest | 95.6% | 0.95 | 0.93 |
| GradientBoosting | 95.6% | 0.97 | 0.90 |

#### 特徴量ランキング比較

| 順位 | SHAP | LIME | Permutation | Tree (RF) | Tree (GB) |
|------|------|------|-------------|-----------|-----------|
| 1 | worst area | worst area | worst area | worst area | worst radius |
| 2 | worst concave pts | worst concave pts | compactness err | worst concave pts | worst perimeter |
| 3 | worst radius | worst radius | mean concave pts | worst radius | worst concave pts |
| 4 | worst perimeter | worst perimeter | mean smoothness | mean concave pts | worst texture |
| 5 | mean concave pts | worst texture | worst concave pts | worst perimeter | mean concave pts |

#### Spearman ランキング相関

| | SHAP | LIME | Permutation | Tree(RF) | Tree(GB) |
|---|:---:|:---:|:---:|:---:|:---:|
| **SHAP** | 1.000 | **0.904** | 0.360 | **0.974** | 0.604 |
| **LIME** | — | 1.000 | 0.398 | **0.905** | 0.598 |
| **Permutation** | — | — | 1.000 | 0.403 | 0.026 |
| **Tree(RF)** | — | — | — | 1.000 | 0.543 |
| **Tree(GB)** | — | — | — | — | 1.000 |

> 太字: ρ > 0.8 (高い一致)

### 2.2 Problem 2: 画像分類（MNIST）

#### モデル性能

| モデル | Test Accuracy |
|--------|:---:|
| SimpleCNN (2Conv + 2FC) | 99.33% |

#### 手法特性比較

| 観点 | Grad-CAM | Integrated Gradients | Occlusion |
|------|:---:|:---:|:---:|
| 空間解像度 | 14x14 → 28x28 | 28x28 (native) | ウィンドウ依存 |
| ノイズレベル | 低 | 高 (SmoothGradで改善可) | 低〜中 |
| 負の帰属の表示 | 不可 (ReLU) | 可能 | 可能 |
| Convergence delta | — | -0.005 (良好) | — |

---

## 3. 手法選択ディシジョンツリー

```
あなたの問題は？
│
├─ 表形式データ
│   │
│   ├─ 特徴量の全体的な重要度を知りたい
│   │   ├─ 木構造モデル → TreeSHAP (高速+理論保証)
│   │   ├─ その他のモデル → Permutation Importance (簡単)
│   │   └─ 相関が高い特徴量あり → SHAP推奨 (Permutationは不正確に)
│   │
│   ├─ 個別予測を説明したい
│   │   ├─ 理論的正当性重視 → SHAP Waterfall
│   │   └─ 直感的にわかりやすく → LIME
│   │
│   └─ 特徴量と予測の関係を可視化したい
│       ├─ 1変数の効果 → PDP + ICE
│       ├─ 2変数の交互作用 → 2D PDP
│       └─ 相関する特徴量あり → ALE (PDPの代替)
│
└─ 画像データ
    │
    ├─ 高速に注目領域を把握したい
    │   └─ Grad-CAM (1回のfwd+bwd)
    │
    ├─ 精密なピクセル帰属が必要
    │   └─ Integrated Gradients + SmoothGrad
    │
    ├─ 勾配を使わずに検証したい
    │   └─ Occlusion Sensitivity
    │
    └─ 複数手法で検証したい（推奨）
        └─ Grad-CAM → IG → Occlusion の順で実行
```

---

## 4. 用途別推奨

### 4.1 ステークホルダー別

| 対象者 | 推奨手法 | 理由 |
|--------|---------|------|
| **データサイエンティスト** | SHAP + PDP | 定量的で包括的な分析が可能 |
| **経営層・非技術者** | LIME | 「もしXが○○なら→予測が△△」の条件形式 |
| **規制当局・監査** | SHAP | 理論的保証 (Efficiency公理) が根拠になる |
| **ML エンジニア (デバッグ)** | Grad-CAM + Permutation | 高速で全体像を把握 |
| **研究者 (論文用)** | IG + SHAP | 公理的正当化、再現性 |
| **医療従事者** | LIME + PDP | 閾値の特定、条件ベースの説明 |

### 4.2 要件別

| 要件 | 推奨手法 | 非推奨 |
|------|---------|--------|
| モデル非依存であること | LIME, Permutation, Occlusion | Grad-CAM, TreeSHAP |
| 高速であること | Grad-CAM, TreeSHAP | Occlusion, KernelSHAP |
| 理論的保証があること | **SHAP, IG** | LIME, Occlusion |
| 相関した特徴量がある | **SHAP** | Permutation |
| ピクセルレベルの精度 | **IG** | Grad-CAM |
| 実装が簡単であること | Permutation, Grad-CAM | KernelSHAP |

---

## 5. 全手法の長所・短所サマリー

| 手法 | 最大の長所 | 最大の短所 | 一言でまとめると |
|------|----------|----------|----------------|
| **SHAP** | 唯一の公理的に一貫した帰属 | KernelSHAPは計算コスト大 | 「理論的に最も正しい重要度」 |
| **LIME** | モデル非依存 + 直感的な説明 | 実行ごとに結果が変動 | 「ブラックボックスの局所通訳」 |
| **Permutation** | 実装最簡単、概念も単純 | 相関した特徴量に弱い | 「シャッフルして壊れたら重要」 |
| **PDP / ICE** | 特徴量-予測の関数関係を可視化 | 独立性の仮定が必要 | 「Xが増えたらYはどう変わる？」 |
| **Grad-CAM** | CNNの注目領域を高速に可視化 | 空間解像度が低い | 「CNNはここを見ている」 |
| **Integrated Gradients** | ピクセル精度 + 公理保証 | ノイズが多い | 「数学的に正しいピクセル帰属」 |
| **Occlusion** | 勾配不要 + 最も直感的 | 計算コストが最大 | 「隠して壊れたら重要」 |

---

## 6. 本実験から得られた教訓

### 6.1 手法間の一致度

```
高い一致 (ρ > 0.8):
  SHAP ↔ Tree Feature Importance (RF): 0.974
  SHAP ↔ LIME:                         0.904
  LIME ↔ Tree Feature Importance (RF): 0.905

中程度の一致 (0.4 < ρ < 0.8):
  SHAP ↔ Tree Feature Importance (GB): 0.604

低い一致 (ρ < 0.4):
  Permutation ↔ SHAP:                  0.360
  Permutation ↔ Tree (GB):             0.026
```

### 6.2 一致の条件

| 条件 | 一致しやすい | 一致しにくい |
|------|------------|------------|
| 特徴量間の相関 | 低い (独立) | **高い (多重共線性)** |
| モデルの種類 | 同じモデル | 異なるモデル (RF vs GB) |
| 手法の原理 | 類似 (SHAP ≈ LIME) | 異なる (SHAP vs Permutation) |
| データの複雑さ | 単純 (線形に近い) | 複雑 (非線形、交互作用) |

### 6.3 実務上の推奨事項

1. **単一手法に依存しない**: 最低2手法で結果を検証する
2. **上位特徴量の一致を確認**: Top 3-5 が複数手法で一致すれば信頼性高
3. **不一致の原因を調査**: 相関、モデル差、手法の仮定を確認
4. **目的に合った手法を選ぶ**: 全体像→SHAP、個別説明→LIME、関数関係→PDP
5. **相関が高い場合はSHAPを優先**: Permutation Importance の結果は割り引く

---

## 7. ファイル対応表

| 手法 | 実装スクリプト | 解説書 | 生成図 |
|------|-------------|--------|--------|
| SHAP | `problem1_tabular/01_shap_analysis.py` | `01_shap_guide.md` | `shap_summary_beeswarm.png`, `shap_summary_bar.png`, `shap_waterfall_sample0.png`, `shap_dependence_top.png` |
| LIME | `problem1_tabular/02_lime_analysis.py` | `02_lime_guide.md` | `lime_sample_*.png`, `lime_global_importance.png` |
| Permutation | `problem1_tabular/03_permutation_importance.py` | `03_permutation_guide.md` | `permutation_importance.png`, `permutation_importance_boxplot.png` |
| PDP/ICE | `problem1_tabular/04_pdp_analysis.py` | `04_pdp_guide.md` | `pdp_ice_top6.png`, `pdp_2d_interaction.png`, `tree_feature_importance.png` |
| 表形式比較 | `problem1_tabular/05_comparison.py` | `05_comparison_guide.md` | `comparison_bar.png`, `comparison_correlation.png` |
| Grad-CAM | `problem2_image/01_gradcam.py` | `01_gradcam_guide.md` | `gradcam_grid.png`, `gradcam_per_class.png` |
| Integrated Gradients | `problem2_image/02_integrated_gradients.py` | `02_integrated_gradients_guide.md` | `integrated_gradients_grid.png`, `ig_per_class.png` |
| Occlusion | `problem2_image/03_occlusion.py` | `03_occlusion_guide.md` | `occlusion_window_comparison.png`, `occlusion_grid.png`, `occlusion_comparison.png` |
| 画像比較 | `problem2_image/04_comparison.py` | `04_comparison_guide.md` | `image_xai_comparison.png` |

---

## 8. 参考文献（統合）

| # | 文献 | 対応手法 |
|---|------|---------|
| 1 | Lundberg & Lee (2017). "A Unified Approach to Interpreting Model Predictions." NeurIPS. | SHAP |
| 2 | Ribeiro et al. (2016). "'Why Should I Trust You?'" KDD. | LIME |
| 3 | Breiman (2001). "Random Forests." Machine Learning. | Permutation Importance |
| 4 | Friedman (2001). "Greedy Function Approximation." Annals of Statistics. | PDP |
| 5 | Goldstein et al. (2015). "Peeking Inside the Black Box." JCGS. | ICE |
| 6 | Selvaraju et al. (2017). "Grad-CAM." ICCV. | Grad-CAM |
| 7 | Sundararajan et al. (2017). "Axiomatic Attribution for Deep Networks." ICML. | Integrated Gradients |
| 8 | Zeiler & Fergus (2014). "Visualizing and Understanding Convolutional Networks." ECCV. | Occlusion |
| 9 | Molnar (2022). "Interpretable Machine Learning." (書籍) | 全般 |
| 10 | Hooker et al. (2019). "A Benchmark for Interpretability Methods." NeurIPS. | 比較評価 |
