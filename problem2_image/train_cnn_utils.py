"""共有ユーティリティ: CNNモデル定義とデータ読み込み"""

import os
import torch
import torch.nn as nn

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


class SimpleCNN(nn.Module):
    """シンプルなCNN: 2層Conv + 2層FC"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # 28→14
        x = self.pool(self.relu(self.conv2(x)))  # 14→7
        x = x.view(-1, 64 * 7 * 7)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


def load_model_and_data(device=None):
    if device is None:
        device = torch.device("cpu")
    model = SimpleCNN().to(device)
    model.load_state_dict(
        torch.load(os.path.join(RESULTS_DIR, "cnn_model.pth"), map_location=device, weights_only=True)
    )
    model.eval()
    data, targets = torch.load(
        os.path.join(RESULTS_DIR, "test_samples.pth"), map_location=device, weights_only=True
    )
    return model, data, targets
