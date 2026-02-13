"""
画像XAI手法比較: Grad-CAM vs Integrated Gradients vs Occlusion
================================================================
同じサンプルに対して3手法を並べて比較し、
それぞれの特性と結果の違いを分析する。
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False
from captum.attr import IntegratedGradients, Occlusion

import sys
sys.path.insert(0, os.path.dirname(__file__))
from train_cnn_utils import SimpleCNN, load_model_and_data

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self._hooks = []
        self._hooks.append(target_layer.register_forward_hook(self._save_act))
        self._hooks.append(target_layer.register_full_backward_hook(self._save_grad))

    def _save_act(self, m, i, o):
        self.activations = o.detach()

    def _save_grad(self, m, gi, go):
        self.gradients = go[0].detach()

    def generate(self, x, target):
        self.model.eval()
        x.requires_grad_(True)
        out = self.model(x)
        self.model.zero_grad()
        oh = torch.zeros_like(out)
        oh[0, target] = 1
        out.backward(gradient=oh)
        w = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((w * self.activations).sum(dim=1)).squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        cam = F.interpolate(
            torch.tensor(cam).unsqueeze(0).unsqueeze(0),
            size=(28, 28), mode="bilinear", align_corners=False,
        ).squeeze().numpy()
        return cam

    def remove(self):
        for h in self._hooks:
            h.remove()


def main():
    device = torch.device("cpu")
    model, data, targets = load_model_and_data(device)

    print("=" * 60)
    print("画像XAI手法の統合比較")
    print("=" * 60)

    ig = IntegratedGradients(model)
    occ = Occlusion(model)

    # --- メイン比較図: 8サンプル × 4列 (Original, Grad-CAM, IG, Occlusion) ---
    n_samples = 8
    fig, axes = plt.subplots(n_samples, 4, figsize=(16, n_samples * 4))
    col_titles = ["Original", "Grad-CAM", "Integrated Gradients", "Occlusion"]

    for i in range(n_samples):
        input_t = data[i:i+1].clone().detach()
        true_label = targets[i].item()
        pred = model(input_t).argmax(dim=1).item()
        prob = torch.softmax(model(input_t), dim=1).detach().cpu().numpy()[0]
        img = data[i].squeeze().numpy() * 0.3081 + 0.1307

        # (a) Original
        axes[i, 0].imshow(img, cmap="gray")
        color = "green" if pred == true_label else "red"
        axes[i, 0].set_title(
            f"True:{true_label} Pred:{pred} (p={prob[pred]:.2f})" if i == 0 else "",
            fontsize=10, color=color,
        )
        axes[i, 0].set_ylabel(f"T:{true_label} P:{pred}", fontsize=10, color=color)
        axes[i, 0].axis("off")

        # (b) Grad-CAM
        gc = GradCAM(model, model.conv2)
        cam = gc.generate(input_t.clone().detach(), pred)
        gc.remove()
        axes[i, 1].imshow(img, cmap="gray", alpha=0.6)
        axes[i, 1].imshow(cam, cmap="jet", alpha=0.5)
        axes[i, 1].axis("off")

        # (c) Integrated Gradients
        baseline = torch.zeros_like(input_t)
        attr_ig = ig.attribute(input_t.requires_grad_(True), baselines=baseline, target=pred, n_steps=50)
        attr_ig_np = attr_ig.squeeze().detach().cpu().numpy()
        vmax_ig = max(abs(attr_ig_np.min()), abs(attr_ig_np.max())) + 1e-8
        axes[i, 2].imshow(img, cmap="gray", alpha=0.5)
        axes[i, 2].imshow(attr_ig_np, cmap="seismic", alpha=0.6, vmin=-vmax_ig, vmax=vmax_ig)
        axes[i, 2].axis("off")

        # (d) Occlusion
        attr_occ = occ.attribute(
            input_t.clone().detach(), strides=(1, 2, 2),
            sliding_window_shapes=(1, 5, 5), baselines=0, target=pred,
        )
        attr_occ_np = attr_occ.squeeze().detach().cpu().numpy()
        vmax_occ = max(abs(attr_occ_np.min()), abs(attr_occ_np.max())) + 1e-8
        axes[i, 3].imshow(img, cmap="gray", alpha=0.5)
        axes[i, 3].imshow(attr_occ_np, cmap="seismic", alpha=0.6, vmin=-vmax_occ, vmax=vmax_occ)
        axes[i, 3].axis("off")

    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=13, fontweight="bold")

    plt.suptitle("XAI手法比較: Grad-CAM vs Integrated Gradients vs Occlusion", fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "image_xai_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("保存: image_xai_comparison.png")

    # --- 手法特性サマリー ---
    print("\n--- 手法特性比較 ---")
    print(f"{'手法':25s} {'粒度':10s} {'計算コスト':10s} {'勾配必要':10s} {'理論的保証':10s}")
    print("-" * 65)
    print(f"{'Grad-CAM':25s} {'領域':10s} {'低':10s} {'Yes':10s} {'No':10s}")
    print(f"{'Integrated Gradients':25s} {'ピクセル':10s} {'中':10s} {'Yes':10s} {'Yes':10s}")
    print(f"{'Occlusion':25s} {'パッチ':10s} {'高':10s} {'No':10s} {'No':10s}")


if __name__ == "__main__":
    main()
