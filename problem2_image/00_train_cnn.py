"""
Problem 2: 画像分類モデル学習
==============================
データセット: MNIST (手書き数字 0-9)
モデル: シンプルな CNN (PyTorch)

28×28 グレースケール画像 → 10クラス分類
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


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


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # データ読み込み
    data_dir = os.path.join(RESULTS_DIR, "mnist_data")
    train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    print(f"Train: {len(train_dataset)}, Test: {len(test_dataset)}")

    # モデル・オプティマイザ
    model = SimpleCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # 学習 (3 epoch で十分)
    model.train()
    for epoch in range(3):
        total_loss = 0
        correct = 0
        total = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        acc = correct / total
        print(f"Epoch {epoch+1}/3 - Loss: {total_loss/len(train_loader):.4f}, Acc: {acc:.4f}")

    # テスト精度
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

    print(f"\nTest Accuracy: {correct/total:.4f}")

    # モデル保存
    model_path = os.path.join(RESULTS_DIR, "cnn_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"モデルを {model_path} に保存しました。")

    # テストサンプルも保存
    test_samples = []
    for data, target in test_loader:
        test_samples.append((data, target))
        break
    torch.save(test_samples[0], os.path.join(RESULTS_DIR, "test_samples.pth"))
    print("テストサンプルを保存しました。")


if __name__ == "__main__":
    main()
