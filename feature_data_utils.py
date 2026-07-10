import os
import glob
from typing import List, Tuple

import numpy as np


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
            if not line or ":" not in line:
                continue
            _, values_str = line.split(":", 1)
            values_str = values_str.strip()
            if not values_str:
                continue
            for p in values_str.split(","):
                p = p.strip()
                if not p:
                    continue
                # 某些特征文件中可能包含非数字或截断内容，这里做健壮性处理
                try:
                    feats.append(float(p))
                except ValueError:
                    # 直接跳过无法解析的 token，避免中断整个数据加载流程
                    continue
    return np.asarray(feats, dtype=np.float32)


def load_dataset(feature_root: str) -> Tuple[np.ndarray, np.ndarray]:
    """遍历 feature_root 下各类别文件夹，返回 X, y。"""
    samples: List[np.ndarray] = []
    labels: List[int] = []

    for cls_name in CLASS_NAMES:
        cls_dir = os.path.join(feature_root, cls_name)
        pattern = os.path.join(cls_dir, "*.features")
        files = sorted(glob.glob(pattern))
        label = NAME_TO_LABEL[cls_name]
        for fp in files:
            feat = load_feature_file(fp)
            samples.append(feat)
            labels.append(label)

    if not samples:
        raise RuntimeError(f"No .features files found under {feature_root}")

    # 对齐维度（以第一条为基准）
    max_dim = max(feat.shape[0] for feat in samples)
    aligned = []
    for feat in samples:
        if feat.shape[0] < max_dim:
            pad = np.zeros(max_dim - feat.shape[0], dtype=np.float32)
            feat = np.concatenate([feat, pad], axis=0)
        elif feat.shape[0] > max_dim:
            feat = feat[:max_dim]
        aligned.append(feat)

    X = np.stack(aligned, axis=0)  # (N, D)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
):
    """简单随机划分 train/val/test。"""
    assert X.shape[0] == y.shape[0]
    n = X.shape[0]
    rng = np.random.RandomState(seed)
    indices = np.arange(n)
    rng.shuffle(indices)

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    idx_train = indices[:train_end]
    idx_val = indices[train_end:val_end]
    idx_test = indices[val_end:]

    return (
        X[idx_train], y[idx_train],
        X[idx_val], y[idx_val],
        X[idx_test], y[idx_test],
    )
