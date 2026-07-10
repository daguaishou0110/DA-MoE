"""Export fixed train/val/test indices for reproducibility (seed=42, 70/15/15)."""

import json
import os

import numpy as np

from feature_data_utils import load_dataset


def export_splits(seed: int = 42, train_ratio: float = 0.7, val_ratio: float = 0.15) -> None:
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    X, y = load_dataset(feature_root)

    n = X.shape[0]
    rng = np.random.RandomState(seed)
    indices = np.arange(n)
    rng.shuffle(indices)

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    idx_train = indices[:train_end]
    idx_val = indices[train_end:val_end]
    idx_test = indices[val_end:]

    os.makedirs("splits", exist_ok=True)

    payload = {
        "seed": seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": 1.0 - train_ratio - val_ratio,
        "n_samples": int(n),
        "idx_train": idx_train.tolist(),
        "idx_val": idx_val.tolist(),
        "idx_test": idx_test.tolist(),
    }
    json_path = os.path.join("splits", f"train_val_test_seed{seed}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    npz_path = os.path.join("splits", f"train_val_test_seed{seed}.npz")
    np.savez(npz_path, idx_train=idx_train, idx_val=idx_val, idx_test=idx_test, y=y)

    print(f"Exported {n} samples -> {json_path}")


if __name__ == "__main__":
    export_splits()
