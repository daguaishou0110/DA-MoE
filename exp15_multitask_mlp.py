"""实验15：多任务 MLP（同时预测 8 类标签 + 病变/正常二分类）。

- 主任务：8 类多分类 (Kvasir 原始 8 类)
- 辅任务：病变 vs 正常 二分类（将 5 类病变合并为 1，3 类正常合并为 0）

网络结构：
- 共享 backbone MLP：input_dim -> 256 -> 128
- 两个输出头：
  - head_multi: 128 -> 8 类
  - head_binary: 128 -> 2 类

损失：
- total_loss = loss_multi + alpha * loss_binary, alpha 默认为 1.0
"""

import os
from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from feature_data_utils import load_dataset, train_val_test_split, CLASS_NAMES
from metrics_utils import evaluate_and_save


# 定义正常/病变映射：0/1
NORMAL_CLASSES = {"normal-cecum", "normal-pylorus", "normal-z-line"}


def to_binary_labels(y_multi: np.ndarray) -> np.ndarray:
    """将 8 类标签映射到二分类：0=正常, 1=病变。"""
    name_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    normal_indices = {name_to_idx[name] for name in NORMAL_CLASSES}
    y_bin = np.zeros_like(y_multi, dtype=np.int64)
    for i, label in enumerate(y_multi):
        y_bin[i] = 0 if label in normal_indices else 1
    return y_bin


class MultiTaskMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.head_multi = nn.Linear(128, num_classes)
        self.head_binary = nn.Linear(128, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        logits_multi = self.head_multi(feat)
        logits_binary = self.head_binary(feat)
        return logits_multi, logits_binary


def main():
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    X, y_multi = load_dataset(feature_root)
    y_binary = to_binary_labels(y_multi)

    X_train, y_train_multi, X_val, y_val_multi, X_test, y_test_multi = train_val_test_split(X, y_multi)
    # 二分类标签按相同划分
    _, y_train_bin, _, y_val_bin, _, y_test_bin = train_val_test_split(X, y_binary)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_classes = len(CLASS_NAMES)
    input_dim = X.shape[1]

    def to_loader(Xa, ya_multi, ya_bin, batch_size=64, shuffle=False):
        Xa_t = torch.from_numpy(Xa).float()
        ya_m_t = torch.from_numpy(ya_multi).long()
        ya_b_t = torch.from_numpy(ya_bin).long()
        ds = TensorDataset(Xa_t, ya_m_t, ya_b_t)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = to_loader(X_train, y_train_multi, y_train_bin, batch_size=64, shuffle=True)
    val_loader = to_loader(X_val, y_val_multi, y_val_bin, batch_size=128, shuffle=False)
    test_loader = to_loader(X_test, y_test_multi, y_test_bin, batch_size=128, shuffle=False)

    model = MultiTaskMLP(input_dim=input_dim, num_classes=num_classes, alpha=1.0).to(device)
    criterion_multi = nn.CrossEntropyLoss()
    criterion_bin = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def train_epoch(loader: DataLoader):
        model.train()
        total_loss, total_correct_multi, total = 0.0, 0, 0
        for xb, yb_multi, yb_bin in loader:
            xb = xb.to(device)
            yb_multi = yb_multi.to(device)
            yb_bin = yb_bin.to(device)

            optimizer.zero_grad()
            logits_multi, logits_bin = model(xb)
            loss_multi = criterion_multi(logits_multi, yb_multi)
            loss_bin = criterion_bin(logits_bin, yb_bin)
            loss = loss_multi + model.alpha * loss_bin
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)
            preds_multi = logits_multi.argmax(dim=1)
            total_correct_multi += (preds_multi == yb_multi).sum().item()
            total += xb.size(0)
        return total_loss / total, total_correct_multi / total

    @torch.no_grad()
    def eval_epoch(loader: DataLoader):
        model.eval()
        total_loss, total_correct_multi, total = 0.0, 0, 0
        all_preds_multi, all_labels_multi = [], []
        all_preds_bin, all_labels_bin = [], []
        for xb, yb_multi, yb_bin in loader:
            xb = xb.to(device)
            yb_multi = yb_multi.to(device)
            yb_bin = yb_bin.to(device)

            logits_multi, logits_bin = model(xb)
            loss_multi = criterion_multi(logits_multi, yb_multi)
            loss_bin = criterion_bin(logits_bin, yb_bin)
            loss = loss_multi + model.alpha * loss_bin

            total_loss += loss.item() * xb.size(0)
            preds_multi = logits_multi.argmax(dim=1)
            total_correct_multi += (preds_multi == yb_multi).sum().item()
            total += xb.size(0)

            all_preds_multi.append(preds_multi.cpu().numpy())
            all_labels_multi.append(yb_multi.cpu().numpy())

            preds_bin = logits_bin.argmax(dim=1)
            all_preds_bin.append(preds_bin.cpu().numpy())
            all_labels_bin.append(yb_bin.cpu().numpy())

        avg_loss = total_loss / total
        acc_multi = total_correct_multi / total
        y_pred_multi = np.concatenate(all_preds_multi, axis=0)
        y_true_multi = np.concatenate(all_labels_multi, axis=0)
        y_pred_bin = np.concatenate(all_preds_bin, axis=0)
        y_true_bin = np.concatenate(all_labels_bin, axis=0)
        return avg_loss, acc_multi, y_true_multi, y_pred_multi, y_true_bin, y_pred_bin

    epochs = 30
    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc_multi = train_epoch(train_loader)
        val_loss, val_acc_multi, _, _, _, _ = eval_epoch(val_loader)
        print(
            f"Epoch {epoch:02d}/{epochs} - train_loss={train_loss:.4f}, train_acc_multi={train_acc_multi:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc_multi={val_acc_multi:.4f}"
        )
        if val_acc_multi > best_val_acc:
            best_val_acc = val_acc_multi
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best model with val_acc_multi={best_val_acc:.4f}")

    test_loss, test_acc_multi, y_true_multi, y_pred_multi, y_true_bin, y_pred_bin = eval_epoch(test_loader)
    print("Method: Multi-task MLP (8-class + binary)")
    print(f"Test loss: {test_loss:.4f}, Test multi-class accuracy: {test_acc_multi:.4f}")

    os.makedirs("metrics", exist_ok=True)

    # 主任务：8 类多分类指标
    txt_path_multi = os.path.join("metrics", "exp15_multitask_mlp_multiclass.txt")
    evaluate_and_save(
        y_true=y_true_multi,
        y_pred=y_pred_multi,
        method_name="Multi-task MLP - Multi-class head",
        txt_path=txt_path_multi,
        class_names=CLASS_NAMES,
        extra_info=f"test_loss={test_loss:.6f}, test_acc_multi={test_acc_multi:.6f}",
    )
    print(f"Full multi-class metrics saved to {txt_path_multi}")

    # 辅任务：二分类（病变 vs 正常）指标
    txt_path_bin = os.path.join("metrics", "exp15_multitask_mlp_binary.txt")
    evaluate_and_save(
        y_true=y_true_bin,
        y_pred=y_pred_bin,
        method_name="Multi-task MLP - Binary lesion head",
        txt_path=txt_path_bin,
        class_names=["normal", "lesion"],
        extra_info=f"test_loss={test_loss:.6f}",
    )
    print(f"Full binary metrics saved to {txt_path_bin}")


if __name__ == "__main__":
    main()
