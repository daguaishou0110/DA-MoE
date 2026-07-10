"""Clustering analysis in raw feature space and DA-MoE representation space.

- Loads the same train/val/test split as other experiments.
- Clusters test samples in:
  (1) raw concatenated feature space (X_full), and
  (2) DA-MoE fused descriptor representation space (h_i from DAF backbone).
- Prints majority class and purity for each k-means cluster.

Note: For simplicity this script uses a randomly initialized DA-MoE backbone.
If you have a trained checkpoint for the full DA-MoE model, you can load it
into DAmoEBackbone before extracting representations to obtain more
meaningful clusters.
"""

import os
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix

from feature_data_utils import load_dataset, CLASS_NAMES
from exp17_ablation_moe_attention import (
    DESCRIPTORS,
    load_descriptor_features,
    DescriptorAttentionBackbone,
)


def make_splits(seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create train/val/test splits consistent with other experiments."""
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    X_full, y = load_dataset(feature_root)

    rng = np.random.RandomState(seed)
    n = y.shape[0]
    indices = np.arange(n)
    rng.shuffle(indices)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    idx_train = indices[:train_end]
    idx_val = indices[train_end:val_end]
    idx_test = indices[val_end:]

    return X_full, y, idx_train, idx_val, idx_test


def make_desc_loader(idx_test: np.ndarray, batch_size: int = 128) -> Tuple[DataLoader, np.ndarray, Dict[str, int]]:
    """Build DataLoader for descriptor-split features on the test set."""
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    desc_to_X, y_all = load_descriptor_features(feature_root)

    tensors = []
    for name in DESCRIPTORS:
        X = desc_to_X[name][idx_test]
        tensors.append(torch.from_numpy(X).float())
    y_test = y_all[idx_test]

    ds = TensorDataset(*tensors, torch.from_numpy(y_test).long())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    desc_dims = {name: X.shape[1] for name, X in desc_to_X.items()}
    return loader, y_test, desc_dims


class DAmoEBackbone(nn.Module):
    """DPT + DAF backbone for extracting fused descriptor representations h_i.

    This wraps the DescriptorAttentionBackbone from exp17_ablation_moe_attention.
    """

    def __init__(self, desc_dims: Dict[str, int], d_model: int = 64,
                 num_heads: int = 4, num_layers: int = 2) -> None:
        super().__init__()
        self.backbone = DescriptorAttentionBackbone(
            desc_dims=desc_dims,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
        )

    def forward(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.backbone(inputs)  # (batch, d_model)


def extract_representations(device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract raw features X_full_test and DA-MoE representations H_test on the test set."""
    X_full, y, _, _, idx_test = make_splits(seed=42)
    loader_desc, y_test, desc_dims = make_desc_loader(idx_test)

    # Raw concatenated features on test set
    X_test_full = X_full[idx_test]

    # Build DA-MoE backbone (descriptor-attention fusion)
    model = DAmoEBackbone(desc_dims).to(device)

    # If available, load trained full DA-MoE weights (K=4, d=64) from exp17.
    ckpt_path = os.path.join("checkpoints", "da_moe_full_k4_d64.pth")
    if os.path.isfile(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state, strict=False)
        print(f"Loaded DA-MoE backbone weights from {ckpt_path}")
    else:
        print(f"Warning: checkpoint {ckpt_path} not found, using randomly initialized backbone.")

    model.eval()

    all_h = []
    with torch.no_grad():
        for batch in loader_desc:
            *xs, yb = batch
            xs = [x.to(device) for x in xs]
            inputs = {name: xs[i] for i, name in enumerate(DESCRIPTORS)}
            h = model(inputs)  # (batch, d_model)
            all_h.append(h.cpu().numpy())

    H_test = np.concatenate(all_h, axis=0)  # (N_test, d_model)

    return X_test_full, H_test, y_test


def cluster_and_report(X: np.ndarray, y: np.ndarray, name: str, n_clusters: int = 8) -> None:
    """Run k-means clustering and report majority class and purity per cluster."""
    print(f"\n=== Clustering in {name} space ===")
    print(f"Data shape: {X.shape}, #classes: {len(CLASS_NAMES)}")

    # Optional PCA for stability (can be skipped if X is already low-dimensional)
    if X.shape[1] > 50:
        pca = PCA(n_components=50, random_state=0)
        X_proc = pca.fit_transform(X)
    else:
        X_proc = X

    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    cluster_labels = kmeans.fit_predict(X_proc)

    # confusion_matrix: rows=true class, cols=cluster
    cm = confusion_matrix(y, cluster_labels, labels=np.arange(len(CLASS_NAMES)))
    cluster_major_class = cm.argmax(axis=0)
    cluster_sizes = cm.sum(axis=0)
    cluster_purity = np.divide(cm.max(axis=0), cluster_sizes, out=np.zeros_like(cluster_sizes, dtype=float), where=cluster_sizes>0)

    for k in range(n_clusters):
        cls_idx = int(cluster_major_class[k])
        size = int(cluster_sizes[k])
        purity = float(cluster_purity[k])
        cls_name = CLASS_NAMES[cls_idx] if 0 <= cls_idx < len(CLASS_NAMES) else f"class_{cls_idx}"
        print(
            f"Cluster {k:2d}: size={size:4d}, majority={cls_name:22s}, purity={purity:.3f}"
        )


def plot_tsne(X: np.ndarray, y: np.ndarray, name: str, filename_prefix: str) -> None:
    """Compute a 2D t-SNE embedding and plot it as a scatter plot colored by class.

    This provides an intuitive visualization of how well different GI classes
    are separated in the given feature space (raw vs. DA-MoE representation).
    """

    print(f"\n[TSNE] Computing 2D embedding for {name} space ...")

    # Standardize features roughly via PCA whitening first for stability
    X_proc = X
    if X.shape[1] > 50:
        pca = PCA(n_components=50, random_state=0)
        X_proc = pca.fit_transform(X)

    tsne = TSNE(n_components=2, random_state=0, init="pca", learning_rate="auto", perplexity=30)
    X_2d = tsne.fit_transform(X_proc)

    # Top-conference style matplotlib settings
    mpl.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
    })

    # Use a discrete color map for 8 classes (tab10)
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(len(CLASS_NAMES))]

    fig, ax = plt.subplots(figsize=(5, 4))

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        mask = (y == cls_idx)
        if not np.any(mask):
            continue
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=8,
            alpha=0.7,
            color=colors[cls_idx],
            label=cls_name,
            edgecolors="none",
        )

    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.set_title(f"t-SNE of {name} space")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="best", ncol=2, frameon=True, framealpha=0.9)

    os.makedirs("figures", exist_ok=True)
    png_path = os.path.join("figures", f"{filename_prefix}.png")
    pdf_path = os.path.join("figures", f"{filename_prefix}.pdf")
    fig.tight_layout()
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"[TSNE] Saved t-SNE plot for {name} to {png_path} and {pdf_path}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X_test_full, H_test, y_test = extract_representations(device=device)

    # Clustering in raw concatenated feature space
    cluster_and_report(X_test_full, y_test, name="raw feature", n_clusters=len(CLASS_NAMES))

    # Clustering in DA-MoE fused representation space
    cluster_and_report(H_test, y_test, name="DA-MoE representation", n_clusters=len(CLASS_NAMES))

    # t-SNE visualization for both spaces (colored by ground-truth class)
    plot_tsne(X_test_full, y_test, name="raw feature", filename_prefix="tsne_raw_features")
    plot_tsne(H_test, y_test, name="DA-MoE representation", filename_prefix="tsne_damoe_representation")


if __name__ == "__main__":
    main()
