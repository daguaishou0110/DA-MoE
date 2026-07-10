"""实验1：多类逻辑回归分类器 (Logistic Regression, one-vs-rest)。"""

import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from feature_data_utils import load_dataset, train_val_test_split, CLASS_NAMES
from metrics_utils import evaluate_and_save


def main():
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    X, y = load_dataset(feature_root)
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X, y)

    # 逻辑回归多分类，使用 saga 求解器（适用于多类和大特征维度）
    clf = LogisticRegression(
        multi_class="ovr",
        solver="saga",
        max_iter=200,
        n_jobs=-1,
    )
    clf.fit(np.concatenate([X_train, X_val], axis=0), np.concatenate([y_train, y_val], axis=0))

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("Method: Logistic Regression (OvR)")
    print(f"Test accuracy: {acc:.4f}")
    print("Classification report (per class):")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    os.makedirs("metrics", exist_ok=True)
    txt_path = os.path.join("metrics", "exp01_logistic_regression.txt")
    evaluate_and_save(
        y_true=y_test,
        y_pred=y_pred,
        method_name="Logistic Regression (OvR)",
        txt_path=txt_path,
        class_names=CLASS_NAMES,
        extra_info=f"test_acc={acc:.6f}",
    )
    print(f"Full metrics saved to {txt_path}")


if __name__ == "__main__":
    main()
