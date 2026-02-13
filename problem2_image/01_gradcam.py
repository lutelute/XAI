"""
XAI手法 5: Grad-CAM (Gradient-weighted Class Activation Mapping)
==================================================================
CNNの畳み込み層の勾配を利用して、モデルが注目した領域をヒートマップで可視化する。

原理:
1. ターゲットクラスに対する特徴マップの勾配を計算
2. 各チャネルの勾配の平均値で特徴マップを重み付け
3. ReLUで正の寄与のみ残し、ヒートマップとして可視化

特徴:
- CNNの内部を可視化する代表的手法
- アーキテクチャの変更不要
- どの空間領域が分類に寄与したかを直感的に示す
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

import sys
sys.path.insert(0, os.path.dirname(__file__))
from train_cnn_utils import SimpleCNN, load_model_and_data

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


class GradCAM:
    """Grad-CAM実装"""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._hooks = []
        self._hooks.append(target_layer.register_forward_hook(self._save_activation))
        self._hooks.append(target_layer.register_full_backward_hook(self._save_gradient))

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        input_tensor.requires_grad_(True)
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot)

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        if cam.max() > 0:
            cam = cam / cam.max()

        return cam, target_class, output.softmax(dim=1).detach().cpu().numpy()[0]

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()


def main():
    device = torch.device("cpu")
    model, data, targets = load_model_and_data(device)

    print("=" * 60)
    print("Grad-CAM Analysis")
    print("=" * 60)

    # --- 1. 複数サンプルでGrad-CAM可視化 ---
    fig, axes = plt.subplots(4, 5, figsize=(20, 16))
    for i in range(20):
        row, col = divmod(i, 5)
        gradcam = GradCAM(model, model.conv2)
        input_tensor = data[i:i+1].clone().detach().to(device)
        cam, pred_class, probs = gradcam.generate(input_tensor)
        true_label = targets[i].item()
        gradcam.remove_hooks()

        img_denorm = data[i].squeeze().numpy() * 0.3081 + 0.1307
        cam_resized = F.interpolate(
            torch.tensor(cam).unsqueeze(0).unsqueeze(0),
            size=(28, 28), mode="bilinear", align_corners=False,
        ).squeeze().numpy()

        ax = axes[row, col]
        ax.imshow(img_denorm, cmap="gray", alpha=0.7)
        ax.imshow(cam_resized, cmap="jet", alpha=0.5)
        color = "green" if pred_class == true_label else "red"
        ax.set_title(f"True:{true_label} Pred:{pred_class} (p={probs[pred_class]:.2f})",
                     fontsize=10, color=color)
        ax.axis("off")

    plt.suptitle("Grad-CAM: CNN注目領域の可視化 (conv2層)", fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "gradcam_grid.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("保存: gradcam_grid.png")

    # --- 2. 1サンプルを全10クラスでGrad-CAM ---
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    sample_idx = 0
    true_label = targets[sample_idx].item()

    for cls in range(10):
        row, col = divmod(cls, 5)
        gradcam = GradCAM(model, model.conv2)
        input_tensor = data[sample_idx:sample_idx+1].clone().detach().to(device)
        cam, _, probs = gradcam.generate(input_tensor, target_class=cls)
        gradcam.remove_hooks()

        cam_resized = F.interpolate(
            torch.tensor(cam).unsqueeze(0).unsqueeze(0),
            size=(28, 28), mode="bilinear", align_corners=False,
        ).squeeze().numpy()

        img_denorm = data[sample_idx].squeeze().numpy() * 0.3081 + 0.1307
        ax = axes[row, col]
        ax.imshow(img_denorm, cmap="gray", alpha=0.7)
        ax.imshow(cam_resized, cmap="jet", alpha=0.5)
        marker = " *" if cls == true_label else ""
        ax.set_title(f"Class {cls} (p={probs[cls]:.3f}){marker}", fontsize=11)
        ax.axis("off")

    plt.suptitle(f"Grad-CAM: クラス別注目領域 (True label: {true_label})", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "gradcam_per_class.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("保存: gradcam_per_class.png")

    print(f"\nサンプル0: True={true_label}")


if __name__ == "__main__":
    main()
