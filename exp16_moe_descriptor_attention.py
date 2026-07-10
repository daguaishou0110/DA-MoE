"""实验16：Descriptor 自注意力融合 + MoE 专家模型。

整体结构：
1) Descriptor 级自注意力融合：
   - 将 JCD / Tamura / ColorLayout / EdgeHistogram /
     AutoColorCorrelogram / PHOG 视为 6 个 descriptor token；
   - 每个 descriptor 先映射到同一维度 d_model；
   - 通过 TransformerEncoder 进行自注意力建模，得到融合后的全局表征 h。
2) MoE 专家模块：
   - 设定 K 个专家，每个专家是一个小型 MLP；
   - gating network 根据 h 生成 K 维权重，做 softmax；
   - 每个专家输出 logits_k，最终 logits = sum_k gate_k * logits_k。
3) 在 8 类多分类任务上训练，并输出完整评估指标到 txt。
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
    """将每个 .features 文件拆分为多个 descriptor 矩阵。

    返回：
        desc_to_X: dict[name] -> (N, D_name)
        y: (N,)
    """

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
                    # 加健壮性处理：跳过无法转换为 float 的 token
                    try:
                        vals.append(float(p))
                    except ValueError:
                        continue
                parts_dict[name] = vals
        return parts_dict

    # 先解析所有样本，并统计每个 descriptor 的最大长度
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


class DescriptorAttentionBackbone(nn.Module):
    """Descriptor 级自注意力融合 Backbone。

    将 6 个 descriptor 向量映射到 d_model 维度，
    组成 token 序列 + CLS token，经 TransformerEncoder 得到融合表征 h。"""

    def __init__(
        self,
        desc_dims: Dict[str, int],
        d_model: int,
        num_heads: int,
        num_layers: int,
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
        return cls_out


class ExpertMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoEDescriptorAttentionNet(nn.Module):
    """Descriptor Attention + Mixture-of-Experts 分类网络。"""

    def __init__(
        self,
        desc_dims: Dict[str, int],
        num_classes: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        num_experts: int = 4,
    ) -> None:
        super().__init__()
        self.backbone = DescriptorAttentionBackbone(
            desc_dims=desc_dims,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
        )
        self.num_experts = num_experts
        self.experts = nn.ModuleList(
            [ExpertMLP(in_dim=d_model, num_classes=num_classes) for _ in range(num_experts)]
        )
        # gating network：输入是 backbone 输出的 h (d_model)
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, num_experts),
        )

    def forward(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        # backbone 提取全局表征 h: (batch, d_model)
        h = self.backbone(inputs)
        # gating：得到每个样本对 K 个专家的权重 (batch, K)
        gate_logits = self.gate(h)
        gate_weights = torch.softmax(gate_logits, dim=1)  # soft 路由

        # 对每个专家计算 logits: list[(batch, C)]
        expert_logits = []
        for expert in self.experts:
            expert_logits.append(expert(h))
        # 堆叠为 (batch, K, C)
        stacked = torch.stack(expert_logits, dim=1)
        # gate_weights: (batch, K) -> (batch, K, 1)
        gw = gate_weights.unsqueeze(-1)
        # 加权求和 -> (batch, C)
        logits = (stacked * gw).sum(dim=1)
        return logits


def main():
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    desc_to_X, y = load_descriptor_features(feature_root)

    # 划分 train/val/test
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
    num_experts = 4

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

    model = MoEDescriptorAttentionNet(
        desc_dims=desc_dims,
        num_classes=num_classes,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        num_experts=num_experts,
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
    print("Method: Descriptor-Attention MoE Network")
    print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

    os.makedirs("metrics", exist_ok=True)
    txt_path = os.path.join("metrics", "exp16_moe_descriptor_attention.txt")
    evaluate_and_save(
        y_true=y_true_test,
        y_pred=y_pred_test,
        method_name="Descriptor-Attention MoE Network",
        txt_path=txt_path,
        class_names=CLASS_NAMES,
        extra_info=f"test_loss={test_loss:.6f}, test_acc={test_acc:.6f}",
    )
    print(f"Full metrics saved to {txt_path}")


if __name__ == "__main__":
    main()
