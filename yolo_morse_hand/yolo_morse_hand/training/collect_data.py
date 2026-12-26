"""
Công cụ thu thập dữ liệu chuỗi 21 landmark bàn tay (MediaPipe Hands) cho huấn luyện ST-GCN.

Cách lưu trữ:
- Mỗi mẫu (sequence) là 1 file `.npz` trong `data/landmarks/<class_name>/`
  chứa mảng `landmarks` có shape `(T, 21, 3)` float32 (đã chuẩn hóa gốc cổ tay & tỷ lệ).
- Hỗ trợ chạy trực tiếp từ dòng lệnh (`python -m training.collect_data`) hoặc mở từ nút
  DATA COLLECTION trên giao diện GUI PySide6.
- KHÔNG tạo dữ liệu giả; mọi mẫu đều được quay thật từ webcam qua MediaPipe Hands.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

from config.settings import CLASSES, DATA_LANDMARKS_DIR, ensure_project_dirs
from models.landmark_extractor import HandLandmarkExtractor
from models.stgcn_model import HAND_EDGES
from utils.logger import get_logger

logger = get_logger("CollectData")


def count_landmark_samples(landmarks_dir: Path = DATA_LANDMARKS_DIR) -> Dict[str, int]:
    """Đếm số lượng mẫu chuỗi `.npz` hiện có của từng cử chỉ."""
    counts: Dict[str, int] = {}
    for cls_name in CLASSES:
        folder = landmarks_dir / cls_name
        counts[cls_name] = len(list(folder.glob("*.npz"))) if folder.exists() else 0
    return counts


def _draw_skeleton(frame: np.ndarray, pixel_pts: np.ndarray) -> None:
    """Vẽ nhanh khung xương 21 khớp tay để người dùng kiểm tra chất lượng thu thập."""
    for p1, p2 in HAND_EDGES:
        pt1 = (int(pixel_pts[p1, 0]), int(pixel_pts[p1, 1]))
        pt2 = (int(pixel_pts[p2, 0]), int(pixel_pts[p2, 1]))
        cv2.line(frame, pt1, pt2, (0, 220, 255), 2)
    for i in range(len(pixel_pts)):
        cv2.circle(frame, (int(pixel_pts[i, 0]), int(pixel_pts[i, 1])), 4, (0, 255, 100), -1)


def run_landmark_collector(
    seq_len: int = 24,
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
    landmarks_dir: Path = DATA_LANDMARKS_DIR,
) -> None:
    """Mở cửa sổ OpenCV thu thập chuỗi landmark thật từ webcam cho 3 lớp fist, palm, ok."""
    ensure_project_dirs()
    for cls_name in CLASSES:
        (landmarks_dir / cls_name).mkdir(parents=True, exist_ok=True)

    extractor = HandLandmarkExtractor()
    extractor.load()

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        extractor.release()
        raise RuntimeError(f"Không thể mở webcam index={camera_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    current_cls_idx = 0
    recording = False
    auto_repeat = False
    recorded_frames: list[np.ndarray] = []
    saved_total = 0

    window_name = "Thu Thap Du Lieu Landmark ST-GCN (Nhan Q de thoat)"
    logger.info(f"Bắt đầu thu thập dữ liệu ST-GCN với seq_len={seq_len}.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            lm_res = extractor.extract(frame)

            if lm_res.pixel_landmarks is not None:
                _draw_skeleton(frame, lm_res.pixel_landmarks)

            cls_name = CLASSES[current_cls_idx]
            counts = count_landmark_samples(landmarks_dir)

            if recording:
                if lm_res.valid and lm_res.normalized_landmarks is not None:
                    recorded_frames.append(lm_res.normalized_landmarks)
                if len(recorded_frames) >= seq_len:
                    seq_arr = np.stack(recorded_frames[:seq_len], axis=0).astype(np.float32)
                    ts = int(time.time() * 1000)
                    out_path = landmarks_dir / cls_name / f"{cls_name}_{ts}.npz"
                    np.savez_compressed(
                        out_path,
                        landmarks=seq_arr,
                        label=cls_name,
                        seq_len=seq_len,
                    )
                    saved_total += 1
                    recorded_frames.clear()
                    logger.info(f"Đã lưu mẫu: {out_path.name} ({cls_name})")
                    if not auto_repeat:
                        recording = False

            # Vẽ thanh thông tin trực quan
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 95), (20, 22, 30), -1)
            cv2.putText(
                frame,
                f"LOP [{current_cls_idx + 1}/3]: {cls_name.upper()} | Mau da co: F={counts['fist']} P={counts['palm']} OK={counts['ok']}",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 255),
                2,
            )
            status_str = (
                f"DANG QUAY: {len(recorded_frames)}/{seq_len} frame"
                if recording
                else "SAN SANG (Nhan SPACE de quay 1 mau, R de bat/tat tu dong)"
            )
            color = (0, 80, 255) if recording else (200, 220, 200)
            cv2.putText(frame, status_str, (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1)
            cv2.putText(
                frame,
                f"Hand: {'OK' if lm_res.valid else 'CHUA THAY'} | [1] FIST  [2] PALM  [3] OK  [SPACE] Quay  [R] Auto  [Q] Thoat",
                (14, 86),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (180, 210, 255),
                1,
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key in (ord("1"), ord("2"), ord("3")):
                current_cls_idx = key - ord("1")
                recorded_frames.clear()
                recording = False
            elif key == 32:  # SPACE: quay 1 mẫu
                recorded_frames.clear()
                recording = True
            elif key in (ord("r"), ord("R")):  # Bật/tắt quay tự động liên tục
                auto_repeat = not auto_repeat
                recording = auto_repeat
                recorded_frames.clear()
    finally:
        cap.release()
        extractor.release()
        cv2.destroyAllWindows()
        logger.info(f"Kết thúc thu thập dữ liệu. Đã lưu thêm {saved_total} mẫu mới.")


if __name__ == "__main__":
    run_landmark_collector()
