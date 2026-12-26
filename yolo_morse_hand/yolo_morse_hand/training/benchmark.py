"""
Hệ thống Benchmark công bằng & độc lập cho YOLOv8 và ST-GCN.

Nguyên tắc trung thực:
- Chạy đo trực tiếp trên phần cứng máy hiện tại và lưu kết quả thực tế vào `outputs/results/`.
- Không bao giờ tự bịa số liệu cho bất kỳ mô hình nào chưa được huấn luyện hoặc thiếu dữ liệu.
- Với YOLOv8: thử nghiệm cả 3 kích thước ảnh (320, 416, 640) để đánh giá trade-off tốc độ / chính xác.
- Với ST-GCN: tách rõ 2 phần thời gian (MediaPipe landmark extraction vs ST-GCN forward pass).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
import torch

from config.settings import (
    DATASET_DIR,
    RESULTS_DIR,
    STGCN_BEST_PATH,
    YOLO_ALLOWED_IMGSZ,
    YOLO_BEST_PATH,
    ensure_project_dirs,
)
from models.landmark_extractor import HandLandmarkExtractor
from models.stgcn_model import NUM_HAND_NODES, HandSTGCN
from models.yolo_detector import YOLODetector
from training.evaluate import evaluate_stgcn_on_test, evaluate_yolo_on_val
from utils.device import get_device_label, get_process_memory_mb, resolve_device
from utils.logger import get_logger
from utils.metrics import file_size_mb

logger = get_logger("Benchmark")


def benchmark_yolo_sizes(
    weights_path: Path = YOLO_BEST_PATH,
    imgsz_list: List[int] = YOLO_ALLOWED_IMGSZ,
    conf: float = 0.55,
    max_samples: int = 60,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[Dict[str, Any]]:
    """So sánh tốc độ và độ chính xác YOLOv8 ở các mức imgsz 320 / 416 / 640."""
    results: List[Dict[str, Any]] = []
    if not weights_path.exists():
        if progress_cb:
            progress_cb(f"[BỎ QUA] Không tìm thấy trọng số YOLOv8: {weights_path}")
        return results

    for imgsz in imgsz_list:
        if progress_cb:
            progress_cb(f"Đang benchmark YOLOv8 (imgsz={imgsz}, max_det=1, conf={conf})...")
        ev = evaluate_yolo_on_val(
            weights_path=weights_path,
            imgsz=imgsz,
            conf=conf,
            max_samples=max_samples,
        )
        ev["model_size_mb"] = file_size_mb(weights_path)
        ev["memory_mb"] = round(get_process_memory_mb(), 1)
        results.append(ev)
        if progress_cb and ev.get("available"):
            progress_cb(
                f"  -> imgsz={imgsz}: FPS={ev['avg_fps']:.1f} | "
                f"inf={ev['avg_inference_ms']:.1f}ms | total={ev['avg_total_ms']:.1f}ms | "
                f"acc={ev['metrics']['accuracy']:.4f}"
            )
    return results


def benchmark_stgcn_latency(
    weights_path: Path = STGCN_BEST_PATH,
    seq_len: int = 24,
    num_frames: int = 30,
    preferred_device: str = "auto",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Đo tách biệt:
    1. Thời gian MediaPipe trích xuất 21 landmark trên ảnh thật từ `dataset/images/val`.
    2. Thời gian ST-GCN forward pass trên tensor `(1, 3, T, 21)`.
    3. Tổng độ trễ pipeline và FPS lý thuyết.
    """
    device = resolve_device(preferred_device)
    images_dir = DATASET_DIR / "images" / "val"
    sample_imgs = (
        sorted([p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])[:num_frames]
        if images_dir.exists()
        else []
    )

    if progress_cb:
        progress_cb(f"Đang đo thời gian MediaPipe HandLandmarker trên {len(sample_imgs)} ảnh thật...")

    extract_times: List[float] = []
    extractor = HandLandmarkExtractor()
    try:
        extractor.load()
        for img_path in sample_imgs:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            lm_res = extractor.extract(frame)
            extract_times.append(lm_res.extract_ms)
    finally:
        extractor.release()

    avg_extract_ms = float(np.mean(extract_times)) if extract_times else 0.0

    # Đo forward pass của ST-GCN (dùng weights thật nếu đã train, hoặc ghi chú rõ là đo kiến trúc)
    trained = weights_path.exists()
    if trained:
        ckpt = torch.load(str(weights_path), map_location=device, weights_only=False)
        cfg = ckpt.get("model_config", {})
        model = HandSTGCN(
            in_channels=3,
            num_classes=int(cfg.get("num_classes", 3)),
            base_channels=int(cfg.get("base_channels", 64)),
            temporal_kernel=int(cfg.get("temporal_kernel", 5)),
            dropout=float(cfg.get("dropout", 0.25)),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        size_mb = file_size_mb(weights_path)
    else:
        model = HandSTGCN(in_channels=3, num_classes=3, base_channels=64, temporal_kernel=5).to(device)
        size_mb = 0.0

    model.eval()
    dummy = torch.zeros((1, 3, seq_len, NUM_HAND_NODES), device=device)
    with torch.inference_mode():
        # Warmup
        for _ in range(5):
            _ = model(dummy)
        inf_times: List[float] = []
        for _ in range(50):
            t0 = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inf_times.append((time.perf_counter() - t0) * 1000.0)

    avg_inf_ms = float(np.mean(inf_times))
    total_ms = avg_extract_ms + avg_inf_ms
    avg_fps = (1000.0 / total_ms) if total_ms > 0 else 0.0

    eval_test = evaluate_stgcn_on_test(weights_path=weights_path, seq_len=seq_len, preferred_device=preferred_device)

    result = {
        "trained_weights_available": trained,
        "weights_path": str(weights_path),
        "model_size_mb": size_mb,
        "seq_len": seq_len,
        "mediapipe_avg_ms": round(avg_extract_ms, 2),
        "stgcn_forward_avg_ms": round(avg_inf_ms, 2),
        "total_pipeline_avg_ms": round(total_ms, 2),
        "estimated_fps": round(avg_fps, 2),
        "memory_mb": round(get_process_memory_mb(), 1),
        "held_out_test": eval_test,
    }
    if progress_cb:
        note = "weights thật" if trained else "chưa train (chỉ đo latency kiến trúc)"
        progress_cb(
            f"  -> ST-GCN ({note}): MediaPipe={result['mediapipe_avg_ms']:.1f}ms + "
            f"ST-GCN={result['stgcn_forward_avg_ms']:.2f}ms = {result['total_pipeline_avg_ms']:.1f}ms "
            f"(~{result['estimated_fps']:.1f} FPS)"
        )
    return result


def run_full_benchmark(
    yolo_weights: Path = YOLO_BEST_PATH,
    stgcn_weights: Path = STGCN_BEST_PATH,
    seq_len: int = 24,
    conf: float = 0.55,
    max_yolo_samples: int = 60,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Chạy toàn bộ benchmark công bằng và xuất báo cáo JSON + Markdown."""
    ensure_project_dirs()
    device = resolve_device("auto")
    device_label = get_device_label(device)

    if progress_cb:
        progress_cb(f"Bắt đầu benchmark trên thiết bị: {device_label}")

    yolo_results = benchmark_yolo_sizes(
        weights_path=yolo_weights,
        imgsz_list=YOLO_ALLOWED_IMGSZ,
        conf=conf,
        max_samples=max_yolo_samples,
        progress_cb=progress_cb,
    )
    stgcn_result = benchmark_stgcn_latency(
        weights_path=stgcn_weights,
        seq_len=seq_len,
        progress_cb=progress_cb,
    )

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": device_label,
        "yolov8": yolo_results,
        "stgcn": stgcn_result,
    }

    json_path = RESULTS_DIR / "benchmark_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Tạo bảng tóm tắt Markdown dễ đọc
    lines = [
        "# Báo Cáo Benchmark YOLOv8 vs ST-GCN",
        f"- Thời gian đo: `{report['timestamp']}`",
        f"- Thiết bị: `{report['device']}`",
        "",
        "## YOLOv8 (trên tập ảnh `dataset/images/val`)",
        "| imgsz | FPS | Inference (ms) | Total (ms) | Accuracy | Macro F1 | Model Size (MB) |",
        "|------:|----:|---------------:|-----------:|---------:|---------:|----------------:|",
    ]
    for row in yolo_results:
        if row.get("available"):
            lines.append(
                f"| {row['imgsz']} | {row['avg_fps']:.1f} | {row['avg_inference_ms']:.1f} | "
                f"{row['avg_total_ms']:.1f} | {row['metrics']['accuracy']:.4f} | "
                f"{row['metrics']['f1_macro']:.4f} | {row['model_size_mb']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## ST-GCN (MediaPipe + Graph Network)",
            f"- Trọng số thật đã train: `{stgcn_result['trained_weights_available']}`",
            f"- Độ dài chuỗi T: `{stgcn_result['seq_len']}`",
            f"- MediaPipe extract trung bình: `{stgcn_result['mediapipe_avg_ms']:.2f} ms`",
            f"- ST-GCN forward trung bình: `{stgcn_result['stgcn_forward_avg_ms']:.2f} ms`",
            f"- Tổng độ trễ pipeline: `{stgcn_result['total_pipeline_avg_ms']:.2f} ms`",
            f"- FPS ước tính: `{stgcn_result['estimated_fps']:.2f}`",
        ]
    )
    if stgcn_result["held_out_test"].get("available"):
        m = stgcn_result["held_out_test"]["metrics"]
        lines.append(f"- Test Accuracy: `{m['accuracy']:.4f}` | Macro F1: `{m['f1_macro']:.4f}`")
    else:
        lines.append(f"- Test metrics: _{stgcn_result['held_out_test'].get('reason')}_")

    md_path = RESULTS_DIR / "benchmark_summary.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    if progress_cb:
        progress_cb(f"Đã lưu báo cáo benchmark tại: {md_path}")
    return report


if __name__ == "__main__":
    run_full_benchmark(progress_cb=print)
