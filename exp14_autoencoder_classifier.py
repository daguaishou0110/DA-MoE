"""实验14：Autoencoder 预训练 + 分类头 (Autoencoder-based representation + MLP classifier)。

步骤：
1. 在全部特征上训练一个对称 Autoencoder，学习低维 latent 表示 (e.g. 128 维)。
2. 用 encoder 输出的 latent 作为新特征，训练一个 MLP 分类器。
3. 在测试集上评估并输出完整指标到 txt。
"""

import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from feature_data_utils import load_dataset, train_val_test_split, CLASS_NAMES
from metrics_utils import evaluate_and_save


class AutoEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon


class LatentMLPClassifier(nn.Module):
    def __init__(self, latent_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main():
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    X, y = load_dataset(feature_root)
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X, y)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_classes = len(CLASS_NAMES)
    input_dim = X.shape[1]
    latent_dim = 128

    # 1. 训练 Autoencoder（使用 train+val 以充分利用数据）
    X_ae = np.concatenate([X_train, X_val], axis=0)
    y_ae = np.concatenate([y_train, y_val], axis=0)  # 仅用于后面验证用，不参与 AE 训练

    X_ae_t = torch.from_numpy(X_ae).float()
    ds_ae = TensorDataset(X_ae_t)
    loader_ae = DataLoader(ds_ae, batch_size=128, shuffle=True)

    ae = AutoEncoder(input_dim=input_dim, latent_dim=latent_dim).to(device)
    ae_optimizer = torch.optim.Adam(ae.parameters(), lr=1e-3)
    ae_criterion = nn.MSELoss()

    ae_epochs = 50
    for epoch in range(1, ae_epochs + 1):
        ae.train()
        total_loss = 0.0
        total = 0
        for (xb,) in loader_ae:
            xb = xb.to(device)
            ae_optimizer.zero_grad()
            recon = ae(xb)
            loss = ae_criterion(recon, xb)
            loss.backward()
            ae_optimizer.step()

            total_loss += loss.item() * xb.size(0)
            total += xb.size(0)
        avg_loss = total_loss / total
        if epoch % 10 == 0 or epoch == 1:
            print(f"[Autoencoder] Epoch {epoch:02d}/{ae_epochs} - recon_loss={avg_loss:.6f}")

    # 2. 用 encoder 生成 train/val/test 的 latent 表示
    ae.eval()

    def encode_numpy(X_in: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            X_t = torch.from_numpy(X_in).float().to(device)
            z = ae.encode(X_t)
            return z.cpu().numpy()

    Z_train = encode_numpy(X_train)
    Z_val = encode_numpy(X_val)
    Z_test = encode_numpy(X_test)

    # 3. 在 latent 空间上训练 MLP 分类器
    def to_loader(Xa, ya, batch_size=64, shuffle=False):
        Xa_t = torch.from_numpy(Xa).float()
        ya_t = torch.from_numpy(ya).long()
        ds = TensorDataset(Xa_t, ya_t)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = to_loader(Z_train, y_train, batch_size=64, shuffle=True)
    val_loader = to_loader(Z_val, y_val, batch_size=128, shuffle=False)
    test_loader = to_loader(Z_test, y_test, batch_size=128, shuffle=False)

    clf = LatentMLPClassifier(latent_dim=latent_dim, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(clf.parameters(), lr=1e-3)

    def train_epoch(loader: DataLoader):
        clf.train()
        total_loss, total_correct, total = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = clf(xb)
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
        clf.eval()
        total_loss, total_correct, total = 0.0, 0, 0
        all_preds, all_labels = [], []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = clf(xb)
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
            f"[Classifier] Epoch {epoch:02d}/{epochs} - train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = clf.state_dict()

    if best_state is not None:
        clf.load_state_dict(best_state)
        print(f"Loaded best classifier with val_acc={best_val_acc:.4f}")

    test_loss, test_acc, y_true_test, y_pred_test = eval_epoch(test_loader)
    print("Method: Autoencoder + Latent MLP Classifier")
    print(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

    os.makedirs("metrics", exist_ok=True)
    txt_path = os.path.join("metrics", "exp14_autoencoder_classifier.txt")
    evaluate_and_save(
        y_true=y_true_test,
        y_pred=y_pred_test,
        method_name="Autoencoder + Latent MLP Classifier",
        txt_path=txt_path,
        class_names=CLASS_NAMES,
        extra_info=f"test_loss={test_loss:.6f}, test_acc={test_acc:.6f}",
    )
    print(f"Full metrics saved to {txt_path}")


if __name__ == "__main__":
    main()
