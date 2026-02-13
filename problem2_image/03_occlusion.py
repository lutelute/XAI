"""
XAI手法 7: Occlusion Sensitivity
====================================
入力画像の一部を遮蔽（マスク）しながら予測の変化を観察し、
各領域の重要度を可視化する。

原理:
1. 入力画像上をスライディングウィンドウで走査
2. 各位置で一定サイズの領域をマスク（グレーや0で置換）
3. マスク時の予測確率の変化をマッピング

特徴:
- 最も直感的で理解しやすい手法
- 勾配不要（完全にモデル非依存）
- 計算コストが高い（多数の前向き計算が必要）
- 遮蔽サイズにより結果が変わる
"""

import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False
from captum.attr import Occlusion

import sys
sys.path.insert(0, os.path.dirname(__file__))
from train_cnn_utils import load_model_and_data

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def main():
    device = torch.device("cpu")
    model, data, targets = load_model_and_data(device)

    print("=" * 60)
    print("Occlusion Sensitivity Analysis")
    print("=" * 60)

    occ = Occlusion(model)

    # --- 1. 異なるウィンドウサイズの比較 ---
    window_sizes = [(1, 3, 3), (1, 5, 5), (1, 7, 7)]
    strides = [(1, 1, 1), (1, 2, 2), (1, 3, 3)]
    sample_idx = 0

    input_tensor = data[sample_idx:sample_idx+1].clone().detach()
    true_label = targets[sample_idx].item()
    pred = model(input_tensor).argmax(dim=1).item()
    probs = torch.softmax(model(input_tensor), dim=1).detach().cpu().numpy()[0]
    img_denorm = data[sample_idx].squeeze().numpy() * 0.3081 + 0.1307

    print(f"サンプル {sample_idx}: True={true_label}, Pred={pred}, Prob={probs[pred]:.4f}")

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # 元画像
    axes[0].imshow(img_denorm, cmap="gray")
    axes[0].set_title(f"Original (True:{true_label})", fontsize=12)
    axes[0].axis("off")

    for i, (ws, st) in enumerate(zip(window_sizes, strides)):
        attr = occ.attribute(
            input_tensor, strides=st, sliding_window_shapes=ws,
            baselines=0, target=pred,
        )
        attr_np = attr.squeeze().detach().cpu().numpy()

        ax = axes[i + 1]
        ax.imshow(img_denorm, cmap="gray", alpha=0.5)
        vmax = max(abs(attr_np.min()), abs(attr_np.max())) + 1e-8
        ax.imshow(attr_np, cmap="seismic", alpha=0.6, vmin=-vmax, vmax=vmax)
        ax.set_title(f"Window {ws[1]}x{ws[2]}, Stride {st[1]}", fontsize=12)
        ax.axis("off")

    plt.suptitle("Occlusion Sensitivity: ウィンドウサイズの影響", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "occlusion_window_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("保存: occlusion_window_comparison.png")

    # --- 2. 複数サンプルのOcclusion Map ---
    fig, axes = plt.subplots(4, 5, figsize=(20, 16))

    for i in range(20):
        row, col = divmod(i, 5)
        input_t = data[i:i+1].clone().detach()
        true_l = targets[i].item()
        pred_l = model(input_t).argmax(dim=1).item()
        prob = torch.softmax(model(input_t), dim=1).detach().cpu().numpy()[0]

        attr = occ.attribute(
            input_t, strides=(1, 2, 2), sliding_window_shapes=(1, 5, 5),
            baselines=0, target=pred_l,
        )
        attr_np = attr.squeeze().detach().cpu().numpy()
        img = data[i].squeeze().numpy() * 0.3081 + 0.1307

        ax = axes[row, col]
        ax.imshow(img, cmap="gray", alpha=0.5)
        vmax = max(abs(attr_np.min()), abs(attr_np.max())) + 1e-8
        ax.imshow(attr_np, cmap="seismic", alpha=0.6, vmin=-vmax, vmax=vmax)
        color = "green" if pred_l == true_l else "red"
        ax.set_title(f"T:{true_l} P:{pred_l} ({prob[pred_l]:.2f})", fontsize=10, color=color)
        ax.axis("off")

    plt.suptitle("Occlusion Sensitivity Map (5x5 window)", fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "occlusion_grid.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("保存: occlusion_grid.png")

    # --- 3. Grad-CAMとの比較用: 同じサンプルで並べる ---
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for i in range(5):
        input_t = data[i:i+1].clone().detach()
        true_l = targets[i].item()
        pred_l = model(input_t).argmax(dim=1).item()
        img = data[i].squeeze().numpy() * 0.3081 + 0.1307

        # 元画像
        axes[0, i].imshow(img, cmap="gray")
        axes[0, i].set_title(f"True:{true_l} Pred:{pred_l}", fontsize=11)
        axes[0, i].axis("off")

        # Occlusion
        attr = occ.attribute(
            input_t, strides=(1, 1, 1), sliding_window_shapes=(1, 5, 5),
            baselines=0, target=pred_l,
        )
        attr_np = attr.squeeze().detach().cpu().numpy()
        axes[1, i].imshow(img, cmap="gray", alpha=0.5)
        vmax = max(abs(attr_np.min()), abs(attr_np.max())) + 1e-8
        axes[1, i].imshow(attr_np, cmap="seismic", alpha=0.6, vmin=-vmax, vmax=vmax)
        axes[1, i].set_title("Occlusion", fontsize=11)
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Original", fontsize=12)
    axes[1, 0].set_ylabel("Occlusion", fontsize=12)
    plt.suptitle("Occlusion Sensitivity: 元画像との比較", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "occlusion_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("保存: occlusion_comparison.png")


if __name__ == "__main__":
    main()
