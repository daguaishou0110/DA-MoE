"""实验3：RBF 核支持向量机分类器 (RBF-kernel SVM)。"""

import os

import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

from feature_data_utils import load_dataset, train_val_test_split, CLASS_NAMES
from metrics_utils import evaluate_and_save


def main():
    feature_root = os.path.join("dataset", "kvasir-dataset-v2-features")
    X, y = load_dataset(feature_root)
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X, y)

    clf = SVC(kernel="rbf", C=1.0, gamma="scale")
    clf.fit(np.concatenate([X_train, X_val], axis=0), np.concatenate([y_train, y_val], axis=0))

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("Method: RBF-kernel SVM (SVC)")
    print(f"Test accuracy: {acc:.4f}")
    print("Classification report (per class):")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    os.makedirs("metrics", exist_ok=True)
    txt_path = os.path.join("metrics", "exp03_rbf_svm.txt")
    evaluate_and_save(
        y_true=y_test,
        y_pred=y_pred,
        method_name="RBF-kernel SVM (SVC)",
        txt_path=txt_path,
        class_names=CLASS_NAMES,
        extra_info=f"test_acc={acc:.6f}",
    )
    print(f"Full metrics saved to {txt_path}")


if __name__ == "__main__":
    main()
