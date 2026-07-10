"""实验13：基于 Transformer Encoder 的 descriptor 自注意力融合网络。

思路：
- 将每个 .features 文件中的 6 个 descriptor (JCD, Tamura, ColorLayout,
  EdgeHistogram, AutoColorCorrelogram, PHOG) 视为 6 个 token；
- 先用线性层把每个 descriptor 向量映射到同一维度 d_model；
- 将 6 个 token 送入一个小型 TransformerEncoder (1-2 层)；
- 对输出 token 做平均池化或使用 CLS token 表示，接分类头输出 8 类。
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
    """与 exp11 相同：按 descriptor 拆分特征矩阵。"""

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

    max_dims: Dict[str, int] = {k: 0 for k in DESCRIPTORS}
    parsed_all: List[Dict[str, List[float]]] = []
    for p in paths:
        d = parse_lines(p)
        parsed_all.append(d)
        for name in DESCRIPTORS:
            if name in d:
                max_dims[name] = max(max_dims[name], len(d[name]))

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


class DescriptorTransformerNet(nn.Module):
    def __init__(
        self,
        desc_dims: Dict[str, int],
        d_model: int,
        num_heads: int,
        num_layers: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.desc_names = list(desc_dims.keys())
        self.proj = nn.ModuleDict()
        for name, dim in desc_dims.items():
            self.proj[name] = nn.Linear(dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embedding = nn.Parameter(torch.zeros(1, len(self.desc_names) + 1, d_model))

        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        # inputs: name -> (batch, D_name)
        batch_size = next(iter(inputs.values())).size(0)

        tokens: List[torch.Tensor] = []
        for name in self.desc_names:
            x = inputs[name]
            t = self.proj[name](x)  # (batch, d_model)
            tokens.append(t.unsqueeze(1))
        x_tokens = torch.cat(tokens, dim=1)  # (batch, num_desc, d_model)

        cls = self.cls_token.expand(batch_size, -1, -1)  # (batch, 1, d_model)
        x_seq = torch.cat([cls, x_tokens], dim=1)  # (batch, 1+num_desc, d_model)

        x_seq = x_seq + self.pos_embedding

        encoded = self.encoder(x_seq)  # (batch, 1+num_desc, d_model)
        cls_out = encoded[:, 0, :]  # (batch, d_model)
        logits = self.head(cls_out)
        return logits


def main():
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    desc_to_X, y = load_descriptor_features(feature_root)

    rng = np.random.RandomState(42)
    n = y.shape[0]
    indices = np.arange(n)
    rng.shuffle(indices)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    idx_train = indices[:train_end]
    idx_val = indices[train_end:val_end]
    idx_test = indices[val_end:]

    desc_dims = {name: X.shape[1] for name, X in desc_to_X.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_classes = len(CLASS_NAMES)
    d_model = 64
    num_heads = 4
    num_layers = 2

    def make_loader(idx: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
        tensors = []
        for name in DESCRIPTORS:
            X = desc_to_X[name][idx]
            tensors.append(torch.from_numpy(X).float())
        y_sel = torch.from_numpy(y[idx]).long()
        ds = TensorDataset(*tensors, y_sel)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(idx_train, batch_size=64, shuffle=True)
    val_loader = make_loader(idx_val, batch_size=128, shuffle=False)
    test_loader = make_loader(idx_test, batch_size=128, shuffle=False)

    model = DescriptorTransformerNet(
        desc_dims=desc_dims,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        num_classes=num_classes,
    ).to(device)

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
    print("Method: Descriptor Transformer Fusion Network")
    print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

    os.makedirs("metrics", exist_ok=True)
    txt_path = os.path.join("metrics", "exp13_transformer_fusion.txt")
    evaluate_and_save(
        y_true=y_true_test,
        y_pred=y_pred_test,
        method_name="Descriptor Transformer Fusion Network",
        txt_path=txt_path,
        class_names=CLASS_NAMES,
        extra_info=f"test_loss={test_loss:.6f}, test_acc={test_acc:.6f}",
    )
    print(f"Full metrics saved to {txt_path}")


if __name__ == "__main__":
    main()
