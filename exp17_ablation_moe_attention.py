"""实验17：Descriptor-Attention + MoE 模型的消融实验。

对比配置：
1) baseline_mlp:  简单 MLP（在拼接的全特征上）
2) attn_only:     仅 descriptor 自注意力 + 单一 MLP 头（无 MoE）
3) moe_only:      简单 MLP + MoE（在全特征上，不做 descriptor attention）
4) full_model:    descriptor 自注意力 + MoE（与 exp16 相同思想）

每种配置分别在相同的 train/val/test 划分上训练，并将测试集指标写入独立 txt。"""

import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from feature_data_utils import CLASS_NAMES, NAME_TO_LABEL, load_dataset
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


class SimpleMLP(nn.Module):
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


class DescriptorAttentionBackbone(nn.Module):
    def __init__(self, desc_dims: Dict[str, int], d_model: int, num_heads: int, num_layers: int) -> None:
        super().__init__()
        self.desc_names = list(desc_dims.keys())
        self.proj = nn.ModuleDict({name: nn.Linear(dim, d_model) for name, dim in desc_dims.items()})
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
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        batch_size = next(iter(inputs.values())).size(0)
        tokens: List[torch.Tensor] = []
        for name in self.desc_names:
            x = inputs[name]
            t = self.proj[name](x)
            tokens.append(t.unsqueeze(1))
        x_tokens = torch.cat(tokens, dim=1)
        cls = self.cls_token.expand(batch_size, -1, -1)
        x_seq = torch.cat([cls, x_tokens], dim=1)
        x_seq = x_seq + self.pos_embedding
        encoded = self.encoder(x_seq)
        return encoded[:, 0, :]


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


class MoEClassifier(nn.Module):
    """MoE 头（给定输入表征 h，输出 num_classes 的 logits）。"""

    def __init__(self, in_dim: int, num_classes: int, num_experts: int = 4) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList(
            [ExpertMLP(in_dim=in_dim, num_classes=num_classes) for _ in range(num_experts)]
        )
        self.gate = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, num_experts),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        gate_logits = self.gate(h)
        gate_weights = torch.softmax(gate_logits, dim=1)  # (batch, K)
        expert_logits = [e(h) for e in self.experts]  # list[(batch, C)]
        stacked = torch.stack(expert_logits, dim=1)  # (batch, K, C)
        gw = gate_weights.unsqueeze(-1)
        logits = (stacked * gw).sum(dim=1)
        return logits


def train_and_eval(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader,
                   device: torch.device, method_name: str, txt_name: str) -> None:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def train_epoch(loader: DataLoader):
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
    def eval_epoch(loader: DataLoader):
        model.eval()
        total_loss, total_correct, total = 0.0, 0, 0
        all_preds, all_labels = [], []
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
            f"[{method_name}] Epoch {epoch:02d}/{epochs} - "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[{method_name}] Loaded best model with val_acc={best_val_acc:.4f}")

    test_loss, test_acc, y_true_test, y_pred_test = eval_epoch(test_loader)
    print(f"[{method_name}] Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

    os.makedirs("metrics", exist_ok=True)
    txt_path = os.path.join("metrics", txt_name)
    evaluate_and_save(
        y_true=y_true_test,
        y_pred=y_pred_test,
        method_name=method_name,
        txt_path=txt_path,
        class_names=CLASS_NAMES,
        extra_info=f"test_loss={test_loss:.6f}, test_acc={test_acc:.6f}",
    )
    print(f"[{method_name}] Full metrics saved to {txt_path}")


def main():
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")

    # 统一划分索引，保证消融之间可比
    # 先用 load_dataset 得到全特征（用于 baseline_mlp 和 moe_only）
    X_full, y = load_dataset(feature_root)
    rng = np.random.RandomState(42)
    n = y.shape[0]
    indices = np.arange(n)
    rng.shuffle(indices)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    idx_train = indices[:train_end]
    idx_val = indices[train_end:val_end]
    idx_test = indices[val_end:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_classes = len(CLASS_NAMES)

    # ===== 配置1：baseline MLP（全特征拼接） =====
    input_dim = X_full.shape[1]

    def make_loader_full(idx: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
        Xa = torch.from_numpy(X_full[idx]).float()
        ya = torch.from_numpy(y[idx]).long()
        ds = TensorDataset(Xa, ya)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader_full = make_loader_full(idx_train, 64, True)
    val_loader_full = make_loader_full(idx_val, 128, False)
    test_loader_full = make_loader_full(idx_test, 128, False)

    baseline_mlp = SimpleMLP(input_dim=input_dim, num_classes=num_classes).to(device)
    train_and_eval(
        baseline_mlp,
        train_loader_full,
        val_loader_full,
        test_loader_full,
        device,
        method_name="Ablation - Baseline MLP (full features)",
        txt_name="exp17_ablation_baseline_mlp.txt",
    )

    # ===== 读取 descriptor 拆分特征（用于 attn_only 和 full_model） =====
    desc_to_X, _ = load_descriptor_features(feature_root)
    desc_dims = {name: X.shape[1] for name, X in desc_to_X.items()}

    def make_loader_desc(idx: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
        tensors = []
        for name in DESCRIPTORS:
            X = desc_to_X[name][idx]
            tensors.append(torch.from_numpy(X).float())
        y_sel = torch.from_numpy(y[idx]).long()
        ds = TensorDataset(*tensors, y_sel)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader_desc = make_loader_desc(idx_train, 64, True)
    val_loader_desc = make_loader_desc(idx_val, 128, False)
    test_loader_desc = make_loader_desc(idx_test, 128, False)

    d_model = 64
    num_heads = 4
    num_layers = 2
    num_experts = 4

    # ===== 配置2：仅 descriptor Attention + 单头 MLP（无 MoE） =====
    class AttnOnlyWrapper(nn.Module):
        def __init__(self, desc_dims: Dict[str, int], num_classes: int) -> None:
            super().__init__()
            self.backbone = DescriptorAttentionBackbone(desc_dims, d_model, num_heads, num_layers)
            self.head = SimpleMLP(input_dim=d_model, num_classes=num_classes)

        def forward(self, batch_inputs: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("Not used")

        def forward_dict(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
            h = self.backbone(inputs)
            return self.head(h)

    attn_model = AttnOnlyWrapper(desc_dims, num_classes).to(device)

    def train_and_eval_attn(model: AttnOnlyWrapper, train_loader, val_loader, test_loader,
                            device: torch.device, method_name: str, txt_name: str):
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        def train_epoch(loader):
            model.train()
            total_loss, total_correct, total = 0.0, 0, 0
            for batch in loader:
                *xs, yb = batch
                xs = [x.to(device) for x in xs]
                yb = yb.to(device)
                inputs = {name: xs[i] for i, name in enumerate(DESCRIPTORS)}

                optimizer.zero_grad()
                logits = model.forward_dict(inputs)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * yb.size(0)
                preds = logits.argmax(dim=1)
                total_correct += (preds == yb).sum().item()
                total += yb.size(0)
            return total_loss / total, total_correct / total

        @torch.no_grad()
        def eval_epoch(loader):
            model.eval()
            total_loss, total_correct, total = 0.0, 0, 0
            all_preds, all_labels = [], []
            for batch in loader:
                *xs, yb = batch
                xs = [x.to(device) for x in xs]
                yb = yb.to(device)
                inputs = {name: xs[i] for i, name in enumerate(DESCRIPTORS)}

                logits = model.forward_dict(inputs)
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
                f"[{method_name}] Epoch {epoch:02d}/{epochs} - "
                f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
            )
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = model.state_dict()

        if best_state is not None:
            model.load_state_dict(best_state)
            print(f"[{method_name}] Loaded best model with val_acc={best_val_acc:.4f}")

        test_loss, test_acc, y_true_test, y_pred_test = eval_epoch(test_loader)
        print(f"[{method_name}] Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

        os.makedirs("metrics", exist_ok=True)
        txt_path = os.path.join("metrics", txt_name)
        evaluate_and_save(
            y_true=y_true_test,
            y_pred=y_pred_test,
            method_name=method_name,
            txt_path=txt_path,
            class_names=CLASS_NAMES,
            extra_info=f"test_loss={test_loss:.6f}, test_acc={test_acc:.6f}",
        )
        print(f"[{method_name}] Full metrics saved to {txt_path}")

        # Save the best model weights for downstream analysis (e.g., clustering).
        if save_path is not None and best_state is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(best_state, save_path)
            print(f"[{method_name}] Best model state_dict saved to {save_path}")

    train_and_eval_attn(
        attn_model,
        train_loader_desc,
        val_loader_desc,
        test_loader_desc,
        device,
        method_name="Ablation - Descriptor Attention Only",
        txt_name="exp17_ablation_attn_only.txt",
    )

    # ===== 配置3：MoE Only（全特征 + MoE） =====
    class MoEOnlyWrapper(nn.Module):
        def __init__(self, input_dim: int, num_classes: int, num_experts: int) -> None:
            super().__init__()
            # 特征 MLP：input_dim -> 256 -> 64，与创新模型 d_model=64 对齐
            self.feat = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
            )
            self.moe = MoEClassifier(in_dim=64, num_classes=num_classes, num_experts=num_experts)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # 先提取 64 维特征，再送入 MoE 头
            h = self.feat(x)
            return self.moe(h)

    moe_only = MoEOnlyWrapper(input_dim=input_dim, num_classes=num_classes, num_experts=num_experts).to(device)
    train_and_eval(
        moe_only,
        train_loader_full,
        val_loader_full,
        test_loader_full,
        device,
        method_name="Ablation - MoE Only (full features)",
        txt_name="exp17_ablation_moe_only.txt",
    )

    # ===== 配置4：Full Model（Descriptor Attention + MoE） =====
    class FullModelWrapper(nn.Module):
        def __init__(self, desc_dims: Dict[str, int], num_classes: int) -> None:
            super().__init__()
            self.backbone = DescriptorAttentionBackbone(desc_dims, d_model, num_heads, num_layers)
            self.moe = MoEClassifier(in_dim=d_model, num_classes=num_classes, num_experts=num_experts)

        def forward_dict(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
            h = self.backbone(inputs)
            return self.moe(h)

    full_model = FullModelWrapper(desc_dims, num_classes).to(device)

    def train_and_eval_full(model: FullModelWrapper, train_loader, val_loader, test_loader,
                            device: torch.device, method_name: str, txt_name: str,
                            save_path: str = None):
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        def train_epoch(loader):
            model.train()
            total_loss, total_correct, total = 0.0, 0, 0
            for batch in loader:
                *xs, yb = batch
                xs = [x.to(device) for x in xs]
                yb = yb.to(device)
                inputs = {name: xs[i] for i, name in enumerate(DESCRIPTORS)}

                optimizer.zero_grad()
                logits = model.forward_dict(inputs)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * yb.size(0)
                preds = logits.argmax(dim=1)
                total_correct += (preds == yb).sum().item()
                total += yb.size(0)
            return total_loss / total, total_correct / total

        @torch.no_grad()
        def eval_epoch(loader):
            model.eval()
            total_loss, total_correct, total = 0.0, 0, 0
            all_preds, all_labels = [], []
            for batch in loader:
                *xs, yb = batch
                xs = [x.to(device) for x in xs]
                yb = yb.to(device)
                inputs = {name: xs[i] for i, name in enumerate(DESCRIPTORS)}

                logits = model.forward_dict(inputs)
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
                f"[{method_name}] Epoch {epoch:02d}/{epochs} - "
                f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
            )
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = model.state_dict()

        if best_state is not None:
            model.load_state_dict(best_state)
            print(f"[{method_name}] Loaded best model with val_acc={best_val_acc:.4f}")

        test_loss, test_acc, y_true_test, y_pred_test = eval_epoch(test_loader)
        print(f"[{method_name}] Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

        os.makedirs("metrics", exist_ok=True)
        txt_path = os.path.join("metrics", txt_name)
        evaluate_and_save(
            y_true=y_true_test,
            y_pred=y_pred_test,
            method_name=method_name,
            txt_path=txt_path,
            class_names=CLASS_NAMES,
            extra_info=f"test_loss={test_loss:.6f}, test_acc={test_acc:.6f}",
        )
        print(f"[{method_name}] Full metrics saved to {txt_path}")

    train_and_eval_full(
        full_model,
        train_loader_desc,
        val_loader_desc,
        test_loader_desc,
        device,
        method_name="Ablation - Full (Descriptor Attention + MoE)",
        txt_name="exp17_ablation_full_model.txt",
        save_path=os.path.join("checkpoints", "da_moe_full_k4_d64.pth"),
    )


if __name__ == "__main__":
    main()
