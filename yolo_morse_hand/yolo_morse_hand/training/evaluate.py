"""
Module đánh giá định lượng mô hình YOLOv8 (trên tập ảnh val) và ST-GCN (trên dữ liệu landmark).
Chỉ đo số liệu thật trên dữ liệu có sẵn; tuyệt đối không tự tạo số liệu giả.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

from config.settings import CLASSES, DATASET_DIR, STGCN_BEST_PATH, YOLO_BEST_PATH
from models.stgcn_model import HandSTGCN
from models.yolo_detector import YOLODetector
from training.dataset import HandLandmarkDataset, load_landmark_file_list, split_dataset_paths
from utils.device import resolve_device
from utils.metrics import compute_classification_metrics


def evaluate_yolo_on_val(
    weights_path: Path = YOLO_BEST_PATH,
    images_dir: Path = DATASET_DIR / "images" / "val",
    labels_dir: Path = DATASET_DIR / "labels" / "val",
    imgsz: int = 416,
    conf: float = 0.55,
    max_samples: int = 130,
) -> Dict[str, Any]:
    """Đánh giá độ chính xác phân loại và độ trễ của YOLOv8 trên tập ảnh `dataset/images/val`."""
    if not weights_path.exists():
        return {"available": False, "reason": f"Không tìm thấy {weights_path}"}
    if not images_dir.exists():
        return {"available": False, "reason": f"Không tìm thấy thư mục {images_dir}"}

    img_files = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )[:max_samples]
    if not img_files:
        return {"available": False, "reason": "Tập val không có ảnh."}

    detector = YOLODetector(weights_path=weights_path, conf=conf, imgsz=imgsz, max_det=1)
    detector.load()

    y_true: List[int] = []
    y_pred: List[int] = []
    total_ms_list: List[float] = []
    inf_ms_list: List[float] = []
    missed = 0

    for img_path in img_files:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        first_line = lbl_path.read_text(encoding="utf-8").strip().splitlines()
        if not first_line:
            continue
        gt_cls = int(float(first_line[0].split()[0]))

        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        res = detector.predict(frame)
        total_ms_list.append(res.total_ms)
        inf_ms_list.append(res.inference_ms)
        y_true.append(gt_cls)
        if res.gesture is not None and res.gesture in CLASSES:
            y_pred.append(CLASSES.index(res.gesture))
        else:
            # Không phát hiện được -> gán -1 (sẽ tính là dự đoán sai)
            y_pred.append(-1)
            missed += 1

    detector.release()

    valid_pairs = [(t, p) for t, p in zip(y_true, y_pred)]
    acc = sum(1 for t, p in valid_pairs if t == p) / float(max(1, len(valid_pairs)))
    # Với Precision/Recall/F1, quy những mẫu miss (-1) về lớp sai để giữ nguyên số lượng mẫu
    y_pred_clean = [p if p >= 0 else (t + 1) % len(CLASSES) for t, p in valid_pairs]
    metrics = compute_classification_metrics(y_true, y_pred_clean, CLASSES)
    metrics["accuracy"] = round(acc, 4)
    avg_total = float(np.mean(total_ms_list)) if total_ms_list else 0.0
    avg_inf = float(np.mean(inf_ms_list)) if inf_ms_list else 0.0

    return {
        "available": True,
        "samples": len(y_true),
        "missed": missed,
        "imgsz": imgsz,
        "conf": conf,
        "avg_inference_ms": round(avg_inf, 2),
        "avg_total_ms": round(avg_total, 2),
        "avg_fps": round((1000.0 / avg_total) if avg_total > 0 else 0.0, 2),
        "metrics": metrics,
    }


def evaluate_stgcn_on_test(
    weights_path: Path = STGCN_BEST_PATH,
    seq_len: int = 24,
    preferred_device: str = "auto",
) -> Dict[str, Any]:
    """Đánh giá ST-GCN trên held-out Test set (15% tách riêng)."""
    if not weights_path.exists():
        return {"available": False, "reason": f"Chưa có trọng số ST-GCN tại {weights_path}"}

    paths, labels = load_landmark_file_list()
    if len(paths) < 9:
        return {"available": False, "reason": f"Chưa đủ dữ liệu landmark (hiện có {len(paths)} mẫu)."}

    _, _, _, _, x_te, y_te = split_dataset_paths(paths, labels)
    ds = HandLandmarkDataset(x_te, y_te, seq_len=seq_len, augment=False)
    device = resolve_device(preferred_device)

    ckpt = torch.load(str(weights_path), map_location=device, weights_only=False)
    cfg = ckpt.get("model_config", {})
    model = HandSTGCN(
        in_channels=3,
        num_classes=int(cfg.get("num_classes", len(CLASSES))),
        base_channels=int(cfg.get("base_channels", 64)),
        temporal_kernel=int(cfg.get("temporal_kernel", 5)),
        dropout=float(cfg.get("dropout", 0.25)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.inference_mode():
        for i in range(len(ds)):
            x, y = ds[i]
            logits = model(x.unsqueeze(0).to(device))
            y_pred.append(int(logits.argmax(dim=1).item()))
            y_true.append(int(y))

    return {
        "available": True,
        "samples": len(y_true),
        "metrics": compute_classification_metrics(y_true, y_pred, CLASSES),
    }
