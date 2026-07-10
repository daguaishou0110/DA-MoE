"""实验12：带残差连接的深层 MLP（Res-MLP）。

在全量特征向量上构建多层残差块：
- 每个残差块：x -> Linear -> BN -> ReLU -> Dropout -> Linear -> +x
- 堆叠多个块，再接分类头，作为比普通 MLP 更复杂的 baseline。
"""

import os
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from feature_data_utils import load_dataset, train_val_test_split, CLASS_NAMES
from metrics_utils import evaluate_and_save


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 256, dropout: float = 0.5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.bn2(out)
        out = out + identity
        out = self.act(out)
        return out


class ResMLPClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, num_blocks: int = 4) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(256, hidden_dim=256, dropout=0.5) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def main():
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    X, y = load_dataset(feature_root)
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X, y)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_classes = len(CLASS_NAMES)
    input_dim = X.shape[1]

    def to_loader(Xa, ya, batch_size=64, shuffle=False):
        Xa_t = torch.from_numpy(Xa).float()
        ya_t = torch.from_numpy(ya).long()
        ds = TensorDataset(Xa_t, ya_t)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = to_loader(X_train, y_train, batch_size=64, shuffle=True)
    val_loader = to_loader(X_val, y_val, batch_size=128, shuffle=False)
    test_loader = to_loader(X_test, y_test, batch_size=128, shuffle=False)

    model = ResMLPClassifier(input_dim=input_dim, num_classes=num_classes, num_blocks=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def train_epoch(loader: DataLoader) -> Tuple[float, float]:
        model.train()
        total_loss, total_correct, total = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == yb).sum().item()
            total += xb.size(0)
        return total_loss / total, total_correct / total

    @torch.no_grad()
    def eval_epoch(loader: DataLoader) -> Tuple[float, float, np.ndarray, np.ndarray]:
        model.eval()
        total_loss, total_correct, total = 0.0, 0, 0
        all_preds: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == yb).sum().item()
            total += xb.size(0)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(yb.cpu().numpy())
        avg_loss = total_loss / total
        acc = total_correct / total
        y_pred_all = np.concatenate(all_preds, axis=0)
        y_true_all = np.concatenate(all_labels, axis=0)
        return avg_loss, acc, y_true_all, y_pred_all

    epochs = 30
    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(train_loader)
        val_loss, val_acc, _, _ = eval_epoch(val_loader)
        print(
            f"Epoch {epoch:02d}/{epochs} - train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best model with val_acc={best_val_acc:.4f}")

    test_loss, test_acc, y_true_test, y_pred_test = eval_epoch(test_loader)
    print("Method: Residual MLP Classifier (Res-MLP)")
    print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

    os.makedirs("metrics", exist_ok=True)
    txt_path = os.path.join("metrics", "exp12_residual_mlp.txt")
    evaluate_and_save(
        y_true=y_true_test,
        y_pred=y_pred_test,
        method_name="Residual MLP Classifier (Res-MLP)",
        txt_path=txt_path,
        class_names=CLASS_NAMES,
        extra_info=f"test_loss={test_loss:.6f}, test_acc={test_acc:.6f}",
    )
    print(f"Full metrics saved to {txt_path}")


if __name__ == "__main__":
    main()
