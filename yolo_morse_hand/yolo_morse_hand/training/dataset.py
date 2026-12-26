"""
PyTorch Dataset và bộ chia tập Train / Validation / Test cho dữ liệu landmark ST-GCN.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from config.settings import CLASS_TO_ID, CLASSES, DATA_LANDMARKS_DIR


def _resample_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
    """
    Nội suy tuyến tính (hoặc cắt đều chỉ số) để đưa chuỗi `(T_src, 21, 3)`
    về đúng độ dài `target_len` `(T_dst, 21, 3)`.
    """
    src_len = seq.shape[0]
    if src_len == target_len:
        return seq.astype(np.float32)
    indices = np.linspace(0, src_len - 1, num=target_len)
    idx_low = np.floor(indices).astype(np.int64)
    idx_high = np.minimum(idx_low + 1, src_len - 1)
    alpha = (indices - idx_low)[:, None, None].astype(np.float32)
    return ((1.0 - alpha) * seq[idx_low] + alpha * seq[idx_high]).astype(np.float32)


def load_landmark_file_list(
    landmarks_dir: Path = DATA_LANDMARKS_DIR,
) -> Tuple[List[Path], List[int]]:
    """Quét toàn bộ file `.npz` trong `data/landmarks/<class_name>/`."""
    paths: List[Path] = []
    labels: List[int] = []
    for cls_name in CLASSES:
        folder = landmarks_dir / cls_name
        if not folder.exists():
            continue
        cls_id = CLASS_TO_ID[cls_name]
        for file_path in sorted(folder.glob("*.npz")):
            paths.append(file_path)
            labels.append(cls_id)
    return paths, labels


def split_dataset_paths(
    paths: List[Path],
    labels: List[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Path], List[int], List[Path], List[int], List[Path], List[int]]:
    """
    Chia dữ liệu theo tầng (stratified split) thành 3 tập độc lập:
    - Train (70%): dùng để cập nhật trọng số.
    - Val   (15%): dùng để theo dõi quá khớp (overfitting) & Early Stopping.
    - Test  (15%): held-out test set hoàn toàn tách biệt để đánh giá cuối cùng.
    """
    if len(paths) < 9:
        raise ValueError(
            f"Số lượng mẫu landmark quá ít ({len(paths)} mẫu). "
            "Cần tối thiểu 9 mẫu (khuyến nghị >= 30 mẫu/lớp, tổng >= 90 mẫu)."
        )

    test_ratio = max(0.1, 1.0 - train_ratio - val_ratio)
    stratify_opt = labels if min(labels.count(c) for c in set(labels)) >= 3 else None

    x_train, x_temp, y_train, y_temp = train_test_split(
        paths,
        labels,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
        stratify=stratify_opt,
    )

    rel_test = test_ratio / (val_ratio + test_ratio)
    stratify_temp = y_temp if min(y_temp.count(c) for c in set(y_temp)) >= 2 else None
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=rel_test,
        random_state=seed,
        stratify=stratify_temp,
    )
    return x_train, y_train, x_val, y_val, x_test, y_test


class HandLandmarkDataset(Dataset):
    """Dataset PyTorch trả về tensor `(C=3, T, V=21)` và nhãn lớp `int`."""

    def __init__(
        self,
        paths: List[Path],
        labels: List[int],
        seq_len: int = 24,
        augment: bool = False,
    ) -> None:
        self.paths = list(paths)
        self.labels = list(labels)
        self.seq_len = int(seq_len)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.paths)

    def _apply_augmentation(self, seq: np.ndarray) -> np.ndarray:
        """
        Tăng cường dữ liệu nhẹ trên chuỗi khớp xương để tăng độ tổng quát:
        - Nhiễu Gaussian nhỏ (std=0.015) mô phỏng rung tay / sai số MediaPipe.
        - Co giãn ngẫu nhiên ±8%.
        - Xoay nhẹ trong mặt phẳng XY (±12 độ).
        """
        out = seq.copy()
        # 1. Scale nhẹ
        scale = np.random.uniform(0.92, 1.08)
        out *= scale

        # 2. Xoay nhẹ quanh trục Z (mặt phẳng camera XY)
        angle = np.deg2rad(np.random.uniform(-12.0, 12.0))
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        x = out[:, :, 0].copy()
        y = out[:, :, 1].copy()
        out[:, :, 0] = cos_a * x - sin_a * y
        out[:, :, 1] = sin_a * x + cos_a * y

        # 3. Gaussian jitter
        out += np.random.normal(0.0, 0.015, size=out.shape).astype(np.float32)
        return out

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        data = np.load(self.paths[idx])
        seq = data["landmarks"].astype(np.float32)  # (T, 21, 3)
        seq = _resample_sequence(seq, self.seq_len)

        if self.augment:
            seq = self._apply_augmentation(seq)

        # Đổi chiều (T, V, C) -> (C, T, V) theo chuẩn đầu vào của HandSTGCN
        tensor = torch.from_numpy(seq).permute(2, 0, 1).contiguous()
        return tensor, int(self.labels[idx])
