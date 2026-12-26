"""
Bộ trích xuất 21 khớp xương bàn tay (Hand Landmarks) bằng MediaPipe Hands.

LƯU Ý QUAN TRỌNG:
- MediaPipe ở đây CHỈ đóng vai trò trích xuất đặc trưng hình học (feature extraction),
  KHÔNG phải là mô hình phân loại cử chỉ thứ hai.
- Tự động hỗ trợ API mới (`mediapipe.tasks.vision.HandLandmarker`, dùng file
  `weights/stgcn/hand_landmarker.task`) và fallback về `mp.solutions.hands` nếu chạy
  trên phiên bản MediaPipe cũ hơn.
- Mỗi landmark có 3 tọa độ (x, y, z) đã được chuẩn hóa:
    1. Tịnh tiến gốc tọa độ về cổ tay (landmark index 0).
    2. Chia cho kích thước bàn tay (khoảng cách từ cổ tay 0 đến khớp giữa 9; nếu quá nhỏ
       thì fallback về khoảng cách lớn nhất từ cổ tay tới các khớp còn lại) để mô hình
       bất biến với việc đưa tay lại gần hoặc ra xa camera.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from config.settings import STGCN_WEIGHTS_DIR
from utils.logger import get_logger

logger = get_logger("LandmarkExtractor")

DEFAULT_HAND_LANDMARKER_TASK: Path = STGCN_WEIGHTS_DIR / "hand_landmarker.task"


@dataclass
class LandmarkResult:
    """Kết quả trích xuất landmark từ 1 khung hình webcam."""

    normalized_landmarks: Optional[np.ndarray]  # shape (21, 3), float32, đã chuẩn hóa
    pixel_landmarks: Optional[np.ndarray]       # shape (21, 2), int32 để vẽ khung xương lên GUI
    extract_ms: float                           # Thời gian chạy MediaPipe (ms)
    valid: bool                                 # True nếu phát hiện đầy đủ 21 khớp hợp lệ


def normalize_hand_landmarks(raw_xyz: np.ndarray) -> Optional[np.ndarray]:
    """
    Chuẩn hóa mảng 21 điểm (21, 3):
    - Kiểm tra shape (21, 3) và không chứa NaN / Inf.
    - Trừ tọa độ cổ tay (index 0) để đưa cổ tay về gốc (0, 0, 0).
    - Chia cho kích thước bàn tay (||p_9 - p_0||) để bất biến với khoảng cách camera.
    """
    arr = np.asarray(raw_xyz, dtype=np.float32)
    if arr.shape != (21, 3) or not np.isfinite(arr).all():
        return None

    wrist = arr[0:1, :]
    centered = arr - wrist

    # Dùng chiều dài lòng bàn tay (từ cổ tay 0 -> khớp MCP ngón giữa 9) làm thước đo chuẩn
    scale = float(np.linalg.norm(centered[9]))
    if scale < 1e-4:
        # Fallback nếu khớp 9 trùng cổ tay do góc chụp bất thường
        scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < 1e-4:
        return None

    return (centered / scale).astype(np.float32)


class HandLandmarkExtractor:
    """Trích xuất 21 khớp xương bàn tay từ ảnh BGR OpenCV bằng MediaPipe."""

    def __init__(
        self,
        task_model_path: str | Path = DEFAULT_HAND_LANDMARKER_TASK,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.task_model_path = Path(task_model_path)
        self.max_num_hands = max(1, int(max_num_hands))
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)

        self._backend: Optional[str] = None
        self._landmarker = None
        self._mp = None

    def load(self) -> None:
        """Khởi tạo backend MediaPipe phù hợp với phiên bản đã cài."""
        import mediapipe as mp

        self._mp = mp

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                self._landmarker = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=self.max_num_hands,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self._backend = "solutions"
                logger.info("Đã khởi tạo MediaPipe (legacy mp.solutions.hands).")
                return
            except Exception as exc:
                self._landmarker = None
                logger.warning(
                    f"Không khởi tạo được legacy mp.solutions.hands ({exc}); chuyển sang Tasks API."
                )

        if not self.task_model_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file model MediaPipe HandLandmarker tại: {self.task_model_path}\n"
                "Hãy tải hand_landmarker.task về weights/stgcn/hand_landmarker.task."
            )

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        # Đọc bytes qua Python để tránh lỗi C++ không mở được đường dẫn có ký tự Unicode
        base_options = mp_python.BaseOptions(
            model_asset_buffer=self.task_model_path.read_bytes()
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=self.max_num_hands,
            min_hand_detection_confidence=self.min_detection_confidence,
            min_hand_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._backend = "tasks"
        logger.info(f"Đã khởi tạo MediaPipe Tasks HandLandmarker ({self.task_model_path.name}).")

    def extract(self, frame_bgr: np.ndarray) -> LandmarkResult:
        """Trích xuất và chuẩn hóa 21 landmark từ 1 ảnh BGR OpenCV."""
        if self._landmarker is None or self._mp is None:
            raise RuntimeError("HandLandmarkExtractor chưa được gọi load().")

        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        raw_xyz: Optional[np.ndarray] = None
        pixel_pts: Optional[np.ndarray] = None

        if self._backend == "tasks":
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            detection = self._landmarker.detect(mp_image)
            if detection.hand_landmarks:
                lms = detection.hand_landmarks[0]
                raw_xyz = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
                pixel_pts = np.array(
                    [[int(lm.x * w), int(lm.y * h)] for lm in lms], dtype=np.int32
                )
        elif self._backend == "solutions":
            results = self._landmarker.process(rgb)
            if results.multi_hand_landmarks:
                lms = results.multi_hand_landmarks[0].landmark
                raw_xyz = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
                pixel_pts = np.array(
                    [[int(lm.x * w), int(lm.y * h)] for lm in lms], dtype=np.int32
                )

        extract_ms = (time.perf_counter() - t0) * 1000.0
        if raw_xyz is None:
            return LandmarkResult(
                normalized_landmarks=None,
                pixel_landmarks=None,
                extract_ms=extract_ms,
                valid=False,
            )

        norm = normalize_hand_landmarks(raw_xyz)
        if norm is None:
            return LandmarkResult(
                normalized_landmarks=None,
                pixel_landmarks=pixel_pts,
                extract_ms=extract_ms,
                valid=False,
            )

        return LandmarkResult(
            normalized_landmarks=norm,
            pixel_landmarks=pixel_pts,
            extract_ms=extract_ms,
            valid=True,
        )

    def release(self) -> None:
        """Đóng tài nguyên MediaPipe an toàn."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
        self._landmarker = None
        self._backend = None
        logger.info("Đã giải phóng tài nguyên MediaPipe Hands.")
