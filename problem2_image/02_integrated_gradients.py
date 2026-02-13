"""
XAI手法 6: Integrated Gradients
==================================
入力のベースライン（黒画像）から実際の入力までの経路に沿って
勾配を積分し、各ピクセルの寄与度を算出する。

原理:
1. ベースライン x' (通常は黒画像) と入力 x を結ぶ直線上の点を生成
2. 各中間点での勾配を計算
3. 勾配の積分（台形近似）× (x - x') で寄与度を算出

特徴:
- 公理的に正当化された帰属手法（Completeness, Sensitivity）
- Grad-CAMよりピクセルレベルの細かい帰属が可能
- captumライブラリで簡単に実装可能
"""

import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False
from captum.attr import IntegratedGradients, NoiseTunnel

import sys
sys.path.insert(0, os.path.dirname(__file__))
from train_cnn_utils import load_model_and_data

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    device = torch.device("cpu")
    model, data, targets = load_model_and_data(device)

    print("=" * 60)
    print("Integrated Gradients Analysis (Captum)")
    print("=" * 60)

    ig = IntegratedGradients(model)

    # --- 1. 複数サンプルのIntegrated Gradients ---
    fig, axes = plt.subplots(4, 6, figsize=(24, 16))

    for i in range(8):
        row = (i // 2) * 2 + (i % 2)  # 0,1,2,3行に展開
        # 元のrow計算を修正
        pass

    # レイアウト修正: 8サンプル × (元画像, IG, SmoothGrad)
    fig, axes = plt.subplots(4, 6, figsize=(24, 16))
    sample_indices = list(range(8))

    for i, idx in enumerate(sample_indices):
        row = i // 2
        col_start = (i % 2) * 3

        input_tensor = data[idx:idx+1].clone().detach().requires_grad_(True)
        true_label = targets[idx].item()
        pred = model(input_tensor).argmax(dim=1).item()

        # Integrated Gradients
        baseline = torch.zeros_like(input_tensor)
        attr_ig = ig.attribute(input_tensor, baselines=baseline, target=pred, n_steps=50)
        attr_ig_np = attr_ig.squeeze().detach().cpu().numpy()

        # SmoothGrad (Noise Tunnel + IG)
        nt = NoiseTunnel(ig)
        attr_sg = nt.attribute(
            input_tensor, nt_samples=10, nt_type="smoothgrad",
            baselines=baseline, target=pred, n_steps=20,
        )
        attr_sg_np = attr_sg.squeeze().detach().cpu().numpy()

        img_denorm = data[idx].squeeze().numpy() * 0.3081 + 0.1307

        # 元画像
        ax = axes[row, col_start]
        ax.imshow(img_denorm, cmap="gray")
        color = "green" if pred == true_label else "red"
        ax.set_title(f"True:{true_label} Pred:{pred}", fontsize=10, color=color)
        ax.axis("off")
        if col_start == 0:
            ax.set_ylabel(f"Sample {idx}", fontsize=11)

        # IG
        ax = axes[row, col_start + 1]
        vmax = max(abs(attr_ig_np.min()), abs(attr_ig_np.max()))
        ax.imshow(attr_ig_np, cmap="seismic", vmin=-vmax, vmax=vmax)
        ax.set_title("Integrated Gradients", fontsize=10)
        ax.axis("off")

        # SmoothGrad
        ax = axes[row, col_start + 2]
        vmax = max(abs(attr_sg_np.min()), abs(attr_sg_np.max()))
        ax.imshow(attr_sg_np, cmap="seismic", vmin=-vmax, vmax=vmax)
        ax.set_title("SmoothGrad", fontsize=10)
        ax.axis("off")

    plt.suptitle("Integrated Gradients & SmoothGrad (赤=正の寄与, 青=負の寄与)", fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "integrated_gradients_grid.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("保存: integrated_gradients_grid.png")

    # --- 2. 1サンプルの詳細分析 ---
    sample_idx = 0
    input_tensor = data[sample_idx:sample_idx+1].clone().detach().requires_grad_(True)
    true_label = targets[sample_idx].item()
    pred = model(input_tensor).argmax(dim=1).item()
    probs = torch.softmax(model(input_tensor), dim=1).detach().cpu().numpy()[0]

    print(f"\nサンプル {sample_idx} 詳細分析:")
    print(f"  True: {true_label}, Pred: {pred}, Prob: {probs[pred]:.4f}")

    # 各クラスへのIG
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    baseline = torch.zeros_like(input_tensor)
    img_denorm = data[sample_idx].squeeze().numpy() * 0.3081 + 0.1307

    for cls in range(10):
        row, col = divmod(cls, 5)
        attr = ig.attribute(input_tensor, baselines=baseline, target=cls, n_steps=50)
        attr_np = attr.squeeze().detach().cpu().numpy()

        ax = axes[row, col]
        ax.imshow(img_denorm, cmap="gray", alpha=0.5)
        vmax = max(abs(attr_np.min()), abs(attr_np.max())) + 1e-8
        ax.imshow(attr_np, cmap="seismic", alpha=0.6, vmin=-vmax, vmax=vmax)
        marker = " *" if cls == true_label else ""
        ax.set_title(f"Class {cls} (p={probs[cls]:.3f}){marker}", fontsize=11)
        ax.axis("off")

    plt.suptitle(f"Integrated Gradients: クラス別帰属 (True: {true_label})", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "ig_per_class.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("保存: ig_per_class.png")

    # --- 3. Convergence Delta (品質指標) ---
    attr, delta = ig.attribute(
        input_tensor, baselines=baseline, target=pred,
        n_steps=200, return_convergence_delta=True,
    )
    print(f"  Convergence delta: {delta.item():.6f}")
    print(f"  (0に近いほど近似精度が高い)")


if __name__ == "__main__":
    main()
