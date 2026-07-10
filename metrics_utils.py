"""通用评估工具：计算常用分类指标并将结果写入 txt 文件。

支持的指标包括：TP, TN, FP, FN, REC, PREC, SPEC, ACC, MCC, F1 等。
"""

from typing import Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


def compute_basic_counts(y_true: np.ndarray, y_pred: np.ndarray):
    """根据混淆矩阵计算 TP, TN, FP, FN。

    说明：
    - 对于二分类，这个结果与常规定义一致；
    - 对于多分类，这里采用 one-vs-rest 思路，对每个类别 c 分别计算
      (TP_c, TN_c, FP_c, FN_c)，再在类别维度上求和，得到全局 TP/TN/FP/FN。
    这样可以避免简单用 trace 推导 TN 在多分类下为负数的问题。
    """

    cm = confusion_matrix(y_true, y_pred)
    # cm 形状为 (C, C)
    tp_per_class = np.diag(cm)
    fp_per_class = cm.sum(axis=0) - tp_per_class
    fn_per_class = cm.sum(axis=1) - tp_per_class
    tn_per_class = cm.sum() - (tp_per_class + fp_per_class + fn_per_class)

    tp = int(tp_per_class.sum())
    fp = int(fp_per_class.sum())
    fn = int(fn_per_class.sum())
    tn = int(tn_per_class.sum())
    return tp, tn, fp, fn


def evaluate_and_save(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    method_name: str,
    txt_path: str,
    class_names: Optional[Sequence[str]] = None,
    extra_info: Optional[str] = None,
) -> None:
    """计算多种指标并写入 txt 文件。

    - y_true, y_pred: 一维 numpy 向量
    - method_name: 方法名，写入结果开头
    - txt_path: 结果 txt 保存路径
    - class_names: 可选，传入用于 classification_report
    - extra_info: 可选，附加写入的一些说明文字
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tp, tn, fp, fn = compute_basic_counts(y_true, y_pred)

    acc = accuracy_score(y_true, y_pred)
    # 这里采用 macro 平均来兼容多分类场景
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)

    # Specificity 在多分类时没有唯一标准，这里用 one-vs-rest 的 micro 近似：
    # SPEC = TN / (TN + FP)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )

    lines = []
    lines.append(f"Method: {method_name}")
    if extra_info:
        lines.append(f"Extra info: {extra_info}")
    lines.append("")
    lines.append("Confusion-related counts:")
    lines.append(f"TP: {tp}")
    lines.append(f"TN: {tn}")
    lines.append(f"FP: {fp}")
    lines.append(f"FN: {fn}")
    lines.append("")
    lines.append("Metrics:")
    lines.append(f"ACC (Accuracy): {acc:.6f}")
    lines.append(f"REC (Recall / Sensitivity / TPR, macro): {rec:.6f}")
    lines.append(f"PREC (Precision / PPV, macro): {prec:.6f}")
    lines.append(f"SPEC (Specificity / TNR, micro-style): {spec:.6f}")
    lines.append(f"F1 (macro): {f1:.6f}")
    lines.append(f"MCC (Matthews correlation coefficient): {mcc:.6f}")
    lines.append("")
    lines.append("Classification report per class:")
    lines.append(report)

    content = "\n".join(lines)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(content)
