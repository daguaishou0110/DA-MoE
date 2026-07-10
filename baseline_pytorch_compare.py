import os
import glob
from dataclasses import dataclass
from typing import List, Tuple, Callable, Dict

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split


# ===================== 数据和类别定义 =====================

FEATURE_ROOT = os.path.join("dataset", "kvasir-dataset-v2-features")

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
    feats: List[float] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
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

        first_feat = load_feature_file(self.samples[0][0])
        self.input_dim = int(first_feat.shape[0])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        feat = load_feature_file(path)
        if feat.shape[0] > self.input_dim:
            feat = feat[: self.input_dim]
        elif feat.shape[0] < self.input_dim:
            pad = np.zeros(self.input_dim - feat.shape[0], dtype=np.float32)
            feat = np.concatenate([feat, pad], axis=0)
        x = torch.from_numpy(feat)
        return x, label


# ===================== 多种模型结构 =====================


class MLPBasic(nn.Module):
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
        return self.net(x)


class MLPShallow(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPDeep3(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPWide(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPNarrow(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPBatchNorm(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPLeakyReLU(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPTanh(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.Tanh(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPNoDropout(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPSmallLR(nn.Module):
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
        return self.net(x)


class MLPWeightDecay(nn.Module):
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
        return self.net(x)


# ===================== 实验配置 =====================


@dataclass
class ExperimentConfig:
    name: str
    model_builder: Callable[[int, int], nn.Module]
    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 30


EXPERIMENTS: List[ExperimentConfig] = [
    ExperimentConfig(name="mlp_basic", model_builder=lambda d, c: MLPBasic(d, c)),
    ExperimentConfig(name="mlp_shallow", model_builder=lambda d, c: MLPShallow(d, c)),
    ExperimentConfig(name="mlp_deep3", model_builder=lambda d, c: MLPDeep3(d, c)),
    ExperimentConfig(name="mlp_wide", model_builder=lambda d, c: MLPWide(d, c)),
    ExperimentConfig(name="mlp_narrow", model_builder=lambda d, c: MLPNarrow(d, c)),
    ExperimentConfig(name="mlp_batchnorm", model_builder=lambda d, c: MLPBatchNorm(d, c)),
    ExperimentConfig(name="mlp_leakyrelu", model_builder=lambda d, c: MLPLeakyReLU(d, c)),
    ExperimentConfig(name="mlp_tanh", model_builder=lambda d, c: MLPTanh(d, c)),
    ExperimentConfig(name="mlp_no_dropout", model_builder=lambda d, c: MLPNoDropout(d, c)),
    ExperimentConfig(
        name="mlp_weight_decay",
        model_builder=lambda d, c: MLPWeightDecay(d, c),
        lr=1e-3,
        weight_decay=1e-3,
    ),
]


# ===================== 训练与评估 =====================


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

    dataset = KvasirFeatureDataset(FEATURE_ROOT, CLASS_NAMES)
    input_dim = dataset.input_dim
    num_classes = len(CLASS_NAMES)
    print(f"Total samples: {len(dataset)}, feature dim: {input_dim}")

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

    results: List[Dict[str, float]] = []

    for cfg in EXPERIMENTS:
        print("=" * 80)
        print(f"Experiment: {cfg.name}")

        model = cfg.model_builder(input_dim, num_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )

        best_val_acc = 0.0
        best_state = None

        for epoch in range(1, cfg.epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)

            print(
                f"[{cfg.name}] Epoch {epoch:02d}/{cfg.epochs} - "
                f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
                f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = model.state_dict()

        if best_state is not None:
            model.load_state_dict(best_state)
            print(f"[{cfg.name}] Loaded best model with val_acc = {best_val_acc:.4f}")

        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(
            f"[{cfg.name}] Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}"
        )

        results.append(
            {
                "name": cfg.name,
                "best_val_acc": float(best_val_acc),
                "test_acc": float(test_acc),
                "test_loss": float(test_loss),
            }
        )

    print("\nSummary of all experiments:")
    for r in results:
        print(
            f"{r['name']}: best_val_acc={r['best_val_acc']:.4f}, "
            f"test_acc={r['test_acc']:.4f}, test_loss={r['test_loss']:.4f}"
        )


if __name__ == "__main__":
    main()
