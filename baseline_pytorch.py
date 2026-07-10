import os
import glob
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split


# 根目录：根据你的项目结构修改
FEATURE_ROOT = os.path.join(
    "dataset", "kvasir-dataset-v2-features"
)

# 8 类类别名称
CLASS_NAMES = [
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "normal-cecum",
    "normal-pylorus",
    "normal-z-line",
    "polyps",
    "ulcerative-colitis",
]

NAME_TO_LABEL = {c: i for i, c in enumerate(CLASS_NAMES)}


def load_feature_file(path: str) -> np.ndarray:
    """读取单个 .features 文件，返回一维 numpy 向量。"""
    feats: List[float] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 每行形如 "JCD:..."，按第一个冒号分割
            if ":" not in line:
                continue
            _, values_str = line.split(":", 1)
            values_str = values_str.strip()
            if not values_str:
                continue
            parts = values_str.split(",")
            for p in parts:
                p = p.strip()
                if p == "":
                    continue
                feats.append(float(p))
    return np.asarray(feats, dtype=np.float32)


class KvasirFeatureDataset(Dataset):
    def __init__(self, root: str, class_names: List[str]) -> None:
        super().__init__()
        self.samples: List[Tuple[str, int]] = []

        for cls_name in class_names:
            cls_dir = os.path.join(root, cls_name)
            pattern = os.path.join(cls_dir, "*.features")
            files = sorted(glob.glob(pattern))
            label = NAME_TO_LABEL[cls_name]
            for fp in files:
                self.samples.append((fp, label))

        if not self.samples:
            raise RuntimeError(f"No .features files found under {root}")

        # 读取一条样本，确定特征维度
        first_feat = load_feature_file(self.samples[0][0])
        self.input_dim = int(first_feat.shape[0])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        feat = load_feature_file(path)
        # 安全起见，若尺寸与首样本不一致，则截断或填充
        if feat.shape[0] > self.input_dim:
            feat = feat[: self.input_dim]
        elif feat.shape[0] < self.input_dim:
            pad = np.zeros(self.input_dim - feat.shape[0], dtype=np.float32)
            feat = np.concatenate([feat, pad], axis=0)
        x = torch.from_numpy(feat)  # (input_dim,)
        return x, label


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, input_dim)
        return self.net(x)


def train_one_epoch(model, loader, criterion, optimizer, device) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_samples += x.size(0)

    avg_loss = total_loss / total_samples
    acc = total_correct / total_samples
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_samples += x.size(0)

    avg_loss = total_loss / total_samples
    acc = total_correct / total_samples
    return avg_loss, acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 构建完整数据集
    dataset = KvasirFeatureDataset(FEATURE_ROOT, CLASS_NAMES)
    input_dim = dataset.input_dim
    num_classes = len(CLASS_NAMES)
    print(f"Total samples: {len(dataset)}, feature dim: {input_dim}")

    # 划分 train/val/test，比例 70/15/15
    total_len = len(dataset)
    train_len = int(total_len * 0.7)
    val_len = int(total_len * 0.15)
    test_len = total_len - train_len - val_len

    train_set, val_set, test_set = random_split(
        dataset, [train_len, val_len, test_len],
        generator=torch.Generator().manual_seed(42),
    )

    batch_size = 64
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    model = MLPClassifier(input_dim=input_dim, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 30
    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d}/{epochs} - "
            f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
            f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best model with val_acc = {best_val_acc:.4f}")

    # 在测试集上评估
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test loss: {test_loss:.4f}, test acc: {test_acc:.4f}")


if __name__ == "__main__":
    main()
