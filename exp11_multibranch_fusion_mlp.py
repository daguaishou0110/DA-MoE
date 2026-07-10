"""实验11：多分支特征融合 MLP（按不同 descriptor 分支）。

将每个 .features 文件中的 JCD / Tamura / ColorLayout / EdgeHistogram /
AutoColorCorrelogram / PHOG 视为 6 个子特征分支：
- 每个分支经过各自的小型 MLP 编码
- 然后在高层 concat 融合，再通过全连接分类头输出 8 类。
"""

import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from feature_data_utils import CLASS_NAMES, NAME_TO_LABEL
from metrics_utils import evaluate_and_save


DESCRIPTORS = [
    "JCD",
    "Tamura",
    "ColorLayout",
    "EdgeHistogram",
    "AutoColorCorrelogram",
    "PHOG",
]


def load_descriptor_features(root: str) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """读取每个 descriptor 的特征矩阵，以及标签。

    返回：
    - desc_to_X: dict[name] -> (N, D_name)
    - y: (N,)
    """

    # 收集所有样本路径和标签
    paths: List[str] = []
    labels: List[int] = []
    for cls_name in CLASS_NAMES:
        cls_dir = os.path.join(root, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.endswith(".features"):
                continue
            paths.append(os.path.join(cls_dir, fname))
            labels.append(NAME_TO_LABEL[cls_name])

    if not paths:
        raise RuntimeError(f"No .features files found under {root}")

    # 先统计每个 descriptor 的最大维度
    max_dims: Dict[str, int] = {k: 0 for k in DESCRIPTORS}

    def parse_lines(path: str) -> Dict[str, List[float]]:
        parts_dict: Dict[str, List[float]] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or ":" not in line:
                    continue
                name, values_str = line.split(":", 1)
                name = name.strip()
                values_str = values_str.strip()
                if name not in DESCRIPTORS or not values_str:
                    continue
                vals: List[float] = []
                for p in values_str.split(","):
                    p = p.strip()
                    if not p:
                        continue
                    vals.append(float(p))
                parts_dict[name] = vals
        return parts_dict

    parsed_all: List[Dict[str, List[float]]] = []
    for p in paths:
        d = parse_lines(p)
        parsed_all.append(d)
        for name in DESCRIPTORS:
            if name in d:
                max_dims[name] = max(max_dims[name], len(d[name]))

    # 构建对齐后的矩阵
    n = len(paths)
    desc_to_X: Dict[str, np.ndarray] = {}
    for name in DESCRIPTORS:
        D = max_dims[name]
        X_desc = np.zeros((n, D), dtype=np.float32)
        for i, d in enumerate(parsed_all):
            vals = d.get(name, [])
            arr = np.asarray(vals, dtype=np.float32)
            if arr.shape[0] > D:
                arr = arr[:D]
            X_desc[i, : arr.shape[0]] = arr
        desc_to_X[name] = X_desc

    y = np.asarray(labels, dtype=np.int64)
    return desc_to_X, y


class BranchMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiBranchFusionNet(nn.Module):
    def __init__(self, desc_dims: Dict[str, int], num_classes: int) -> None:
        super().__init__()
        self.branches = nn.ModuleDict()
        fusion_inputs = 0
        for name, dim in desc_dims.items():
            # 每个分支编码到 64 维
            self.branches[name] = BranchMLP(in_dim=dim, hidden_dim=64, out_dim=64)
            fusion_inputs += 64

        self.classifier = nn.Sequential(
            nn.Linear(fusion_inputs, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        # inputs: name -> (batch, D_name)
        feats: List[torch.Tensor] = []
        for name, branch in self.branches.items():
            x = inputs[name]
            feats.append(branch(x))
        fused = torch.cat(feats, dim=1)
        return self.classifier(fused)


def main():
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    desc_to_X, y = load_descriptor_features(feature_root)

    # 统一随机划分 train/val/test
    rng = np.random.RandomState(42)
    n = y.shape[0]
    indices = np.arange(n)
    rng.shuffle(indices)

    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    idx_train = indices[:train_end]
    idx_val = indices[train_end:val_end]
    idx_test = indices[val_end:]

    # 计算每个 descriptor 的维度
    desc_dims = {name: X.shape[1] for name, X in desc_to_X.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_classes = len(CLASS_NAMES)

    # 构建 DataLoader：将各 descriptor 转成 tensor 并打包字典
    def make_loader(idx: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
        tensors = []
        for name in DESCRIPTORS:
            X = desc_to_X[name][idx]
            tensors.append(torch.from_numpy(X).float())
        y_sel = torch.from_numpy(y[idx]).long()
        # 我们将所有 descriptor 拼在一个 TensorDataset 里，顺序是 DESCRIPTORS
        ds = TensorDataset(*tensors, y_sel)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(idx_train, batch_size=64, shuffle=True)
    val_loader = make_loader(idx_val, batch_size=128, shuffle=False)
    test_loader = make_loader(idx_test, batch_size=128, shuffle=False)

    model = MultiBranchFusionNet(desc_dims=desc_dims, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def train_epoch(loader: DataLoader) -> Tuple[float, float]:
        model.train()
        total_loss, total_correct, total = 0.0, 0, 0
        for batch in loader:
            *xs, yb = batch
            xs = [x.to(device) for x in xs]
            yb = yb.to(device)
            inputs = {name: xs[i] for i, name in enumerate(DESCRIPTORS)}

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * yb.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == yb).sum().item()
            total += yb.size(0)
        return total_loss / total, total_correct / total

    @torch.no_grad()
    def eval_epoch(loader: DataLoader) -> Tuple[float, float, np.ndarray, np.ndarray]:
        model.eval()
        total_loss, total_correct, total = 0.0, 0, 0
        all_preds: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []

        for batch in loader:
            *xs, yb = batch
            xs = [x.to(device) for x in xs]
            yb = yb.to(device)
            inputs = {name: xs[i] for i, name in enumerate(DESCRIPTORS)}

            logits = model(inputs)
            loss = criterion(logits, yb)

            total_loss += loss.item() * yb.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == yb).sum().item()
            total += yb.size(0)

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
    print("Method: Multi-Branch Descriptor Fusion MLP")
    print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

    os.makedirs("metrics", exist_ok=True)
    txt_path = os.path.join("metrics", "exp11_multibranch_fusion_mlp.txt")
    evaluate_and_save(
        y_true=y_true_test,
        y_pred=y_pred_test,
        method_name="Multi-Branch Descriptor Fusion MLP",
        txt_path=txt_path,
        class_names=CLASS_NAMES,
        extra_info=f"test_loss={test_loss:.6f}, test_acc={test_acc:.6f}",
    )
    print(f"Full metrics saved to {txt_path}")


if __name__ == "__main__":
    main()
