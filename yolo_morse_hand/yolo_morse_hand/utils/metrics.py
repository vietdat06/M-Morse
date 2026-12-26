"""
Các hàm tính toán chỉ số đánh giá (Accuracy, Precision, Recall, F1, Confusion Matrix)
và bộ theo dõi FPS / độ trễ thời gian thực (rolling average).
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


class RollingTimer:
    """
    Tính trung bình trượt (rolling mean) cho thời gian suy luận (ms), độ trễ (ms) và FPS.
    Dùng cửa sổ trượt (mặc định 30 mẫu gần nhất) để chỉ số hiển thị trên GUI mượt mà,
    không nhảy giật từng frame.
    """

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = max(5, int(window_size))
        self.samples_ms: Deque[float] = deque(maxlen=self.window_size)

    def add_ms(self, duration_ms: float) -> None:
        self.samples_ms.append(max(0.0, float(duration_ms)))

    @property
    def avg_ms(self) -> float:
        if not self.samples_ms:
            return 0.0
        return float(sum(self.samples_ms) / len(self.samples_ms))

    @property
    def fps(self) -> float:
        avg = self.avg_ms
        return (1000.0 / avg) if avg > 1e-6 else 0.0

    def reset(self) -> None:
        self.samples_ms.clear()


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: List[str],
) -> Dict[str, Any]:
    """
    Tính đầy đủ các chỉ số phân loại: Accuracy, Precision, Recall, F1 (macro & weighted),
    báo cáo chi tiết từng lớp và ma trận nhầm lẫn (Confusion Matrix).
    """
    labels = list(range(len(class_names)))
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(y_t, y_p)) if len(y_t) else 0.0
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_t, y_p, labels=labels, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_t, y_p, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_t, y_p, labels=labels)
    report = classification_report(
        y_t,
        y_p,
        labels=labels,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(prec_w), 4),
        "recall_weighted": round(float(rec_w), 4),
        "f1_weighted": round(float(f1_w), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            name: {
                "precision": round(float(report[name]["precision"]), 4),
                "recall": round(float(report[name]["recall"]), 4),
                "f1": round(float(report[name]["f1-score"]), 4),
                "support": int(report[name]["support"]),
            }
            for name in class_names
        },
    }


def file_size_mb(path: Path | str) -> float:
    """Trả về dung lượng file mô hình tính bằng MB."""
    p = Path(path)
    if not p.exists():
        return 0.0
    return round(p.stat().st_size / (1024.0 * 1024.0), 3)
