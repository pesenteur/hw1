from __future__ import annotations

from typing import List, Sequence

import numpy as np


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[true_label, pred_label] += 1
    return matrix


def classification_report_lines(
    matrix: np.ndarray,
    class_names: Sequence[str],
) -> List[str]:
    lines = []
    for idx, class_name in enumerate(class_names):
        true_positive = matrix[idx, idx]
        precision_den = matrix[:, idx].sum()
        recall_den = matrix[idx, :].sum()
        precision = true_positive / precision_den if precision_den else 0.0
        recall = true_positive / recall_den if recall_den else 0.0
        lines.append(
            f"{class_name:>24} | precision={precision:.4f} recall={recall:.4f} support={recall_den}"
        )
    return lines

