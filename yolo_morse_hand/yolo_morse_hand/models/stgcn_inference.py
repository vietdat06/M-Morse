"""
Pipeline suy luận thời gian thực ĐỘC LẬP cho mô hình ST-GCN (Model B).

Luồng xử lý hoàn toàn tách biệt với YOLOv8:
Webcam -> MediaPipe Hands (21 landmark) -> Sequence Buffer (T frame) -> ST-GCN -> Gesture -> Morse Engine

Lưu ý:
- KHÔNG BAO GIỜ import hoặc gọi YOLOv8 ở module này.
- Đo và trả về tách biệt cả 2 thời gian:
    1. `extract_ms`: thời gian MediaPipe trích xuất 21 khớp tay.
    2. `inference_ms`: thời gian mạng PyTorch ST-GCN chạy forward pass.
    3. `total_ms`: tổng độ trễ cả pipeline (extract + buffer + inference).
- Nếu chưa đủ chuỗi frame hoặc tỷ lệ frame có bàn tay quá thấp (`< min_valid_ratio`),
  trả về `gesture=None`, `status='buffering'` hoặc `'insufficient_hand'`.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional

import numpy as np
import torch

from config.settings import CLASSES
from models.landmark_extractor import HandLandmarkExtractor
from models.stgcn_model import NUM_HAND_NODES, HandSTGCN
from utils.device import get_device_label, resolve_device
from utils.logger import get_logger
from utils.metrics import file_size_mb

logger = get_logger("STGCNInference")


@dataclass
class STGCNPredictionResult:
    """Kết quả dự đoán từ pipeline MediaPipe + ST-GCN trên 1 khung hình."""

    gesture: Optional[str]                  # 'fist', 'palm', 'ok' hoặc None (unknown/buffering)
    confidence: float                       # Xác suất Softmax cao nhất [0.0..1.0]
    pixel_landmarks: Optional[np.ndarray]   # (21, 2) để vẽ khung xương lên GUI preview
    extract_ms: float                       # Thời gian trích xuất MediaPipe (ms)
    inference_ms: float                     # Thời gian forward pass của ST-GCN (ms)
    total_ms: float                         # Tổng thời gian xử lý frame (ms)
    buffer_fill_ratio: float                # Mức đầy của bộ đệm chuỗi T frame [0.0..1.0]
    valid_hand_ratio: float                 # Tỷ lệ frame phát hiện được tay trong buffer
    status: str                             # 'ok', 'buffering', 'no_hand', 'low_confidence'


class STGCNInferencePipeline:
    """Pipeline suy luận hoàn chỉnh cho mô hình ST-GCN từ webcam."""

    def __init__(
        self,
        weights_path: str | Path,
        seq_len: int = 24,
        conf_threshold: float = 0.60,
        min_valid_ratio: float = 0.50,
        preferred_device: str = "auto",
    ) -> None:
        self.weights_path = Path(weights_path)
        self.seq_len = max(8, int(seq_len))
        self.conf_threshold = float(conf_threshold)
        self.min_valid_ratio = float(min_valid_ratio)

        self.device: torch.device = resolve_device(preferred_device)
        self.device_label = get_device_label(self.device) + " [FP32]"

        self.extractor = HandLandmarkExtractor()
        self.model: Optional[HandSTGCN] = None
        self.loaded: bool = False
        self.model_size_mb: float = 0.0

        # Bộ đệm chuỗi thời gian (T frame gần nhất) và cờ hợp lệ tương ứng
        self._seq_buffer: Deque[np.ndarray] = deque(maxlen=self.seq_len)
        self._valid_buffer: Deque[bool] = deque(maxlen=self.seq_len)
        self._zero_frame = np.zeros((NUM_HAND_NODES, 3), dtype=np.float32)

    def load(self) -> None:
        """Tải trọng số ST-GCN từ checkpoint .pth và khởi tạo MediaPipe Hands."""
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy trọng số ST-GCN tại: {self.weights_path}\n"
                "Hãy thu thập dữ liệu landmark (Data Collection) và huấn luyện ST-GCN (Train ST-GCN) trước."
            )

        logger.info(f"Đang tải ST-GCN từ: {self.weights_path} | device={self.device_label}")
        checkpoint = torch.load(str(self.weights_path), map_location=self.device, weights_only=False)

        # Đọc siêu tham số kiến trúc lưu cùng checkpoint để luôn khớp khi load lại
        cfg = checkpoint.get("model_config", {}) if isinstance(checkpoint, dict) else {}
        base_channels = int(cfg.get("base_channels", 64))
        temporal_kernel = int(cfg.get("temporal_kernel", 5))
        dropout = float(cfg.get("dropout", 0.25))
        num_classes = int(cfg.get("num_classes", len(CLASSES)))

        self.model = HandSTGCN(
            in_channels=3,
            num_classes=num_classes,
            base_channels=base_channels,
            temporal_kernel=temporal_kernel,
            dropout=dropout,
        ).to(self.device)

        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.model_size_mb = file_size_mb(self.weights_path)
        self.extractor.load()
        self.reset_buffer()

        # Warmup ngắn trên tensor giả
        with torch.inference_mode():
            dummy = torch.zeros((1, 3, self.seq_len, NUM_HAND_NODES), device=self.device)
            _ = self.model(dummy)

        self.loaded = True
        logger.info("Đã tải và warmup ST-GCN + MediaPipe thành công.")

    def update_runtime_params(
        self, seq_len: int, conf_threshold: float, min_valid_ratio: float
    ) -> None:
        """Cập nhật thông số chuỗi và ngưỡng tin cậy từ Settings."""
        new_len = max(8, int(seq_len))
        if new_len != self.seq_len:
            self.seq_len = new_len
            self._seq_buffer = deque(list(self._seq_buffer)[-new_len:], maxlen=new_len)
            self._valid_buffer = deque(list(self._valid_buffer)[-new_len:], maxlen=new_len)
        self.conf_threshold = float(conf_threshold)
        self.min_valid_ratio = float(min_valid_ratio)

    def reset_buffer(self) -> None:
        """Xóa chuỗi landmark tích lũy (khi bắt đầu lại hoặc chuyển mô hình)."""
        self._seq_buffer.clear()
        self._valid_buffer.clear()

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> STGCNPredictionResult:
        """Chạy 1 bước trích xuất landmark -> cập nhật buffer -> suy luận ST-GCN."""
        if not self.loaded or self.model is None:
            raise RuntimeError("STGCNInferencePipeline chưa được gọi load().")

        t_start = time.perf_counter()
        lm_res = self.extractor.extract(frame_bgr)

        if lm_res.valid and lm_res.normalized_landmarks is not None:
            self._seq_buffer.append(lm_res.normalized_landmarks)
            self._valid_buffer.append(True)
        else:
            # Nếu tạm mất tay 1 vài frame, giữ frame rỗng để duy trì trục thời gian
            self._seq_buffer.append(self._zero_frame)
            self._valid_buffer.append(False)

        fill_ratio = len(self._seq_buffer) / float(self.seq_len)
        valid_ratio = sum(self._valid_buffer) / float(max(1, len(self._valid_buffer)))

        # Chưa tích lũy đủ độ dài chuỗi tối thiểu (ít nhất 1/2 seq_len và tối thiểu 6 frame)
        min_ready = max(6, self.seq_len // 2)
        if len(self._seq_buffer) < min_ready:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return STGCNPredictionResult(
                gesture=None,
                confidence=0.0,
                pixel_landmarks=lm_res.pixel_landmarks,
                extract_ms=lm_res.extract_ms,
                inference_ms=0.0,
                total_ms=total_ms,
                buffer_fill_ratio=fill_ratio,
                valid_hand_ratio=valid_ratio,
                status="buffering",
            )

        if valid_ratio < self.min_valid_ratio:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return STGCNPredictionResult(
                gesture=None,
                confidence=0.0,
                pixel_landmarks=lm_res.pixel_landmarks,
                extract_ms=lm_res.extract_ms,
                inference_ms=0.0,
                total_ms=total_ms,
                buffer_fill_ratio=fill_ratio,
                valid_hand_ratio=valid_ratio,
                status="no_hand",
            )

        # Pad đầu chuỗi nếu buffer chưa đủ T (khi đang ở giai đoạn khởi động)
        seq_list = list(self._seq_buffer)
        if len(seq_list) < self.seq_len:
            pad_count = self.seq_len - len(seq_list)
            seq_list = [self._zero_frame] * pad_count + seq_list

        # Chuyển (T, V=21, C=3) -> tensor (1, C=3, T, V=21)
        seq_np = np.stack(seq_list, axis=0)
        tensor = torch.from_numpy(seq_np).permute(2, 0, 1).unsqueeze(0).to(self.device)

        t_inf = time.perf_counter()
        probs = self.model.predict_proba(tensor)[0].detach().cpu().numpy()
        inference_ms = (time.perf_counter() - t_inf) * 1000.0

        best_idx = int(np.argmax(probs))
        best_conf = float(probs[best_idx])
        total_ms = (time.perf_counter() - t_start) * 1000.0

        if best_conf >= self.conf_threshold and 0 <= best_idx < len(CLASSES):
            gesture = CLASSES[best_idx]
            status = "ok"
        else:
            gesture = None
            status = "low_confidence"

        return STGCNPredictionResult(
            gesture=gesture,
            confidence=best_conf,
            pixel_landmarks=lm_res.pixel_landmarks,
            extract_ms=lm_res.extract_ms,
            inference_ms=inference_ms,
            total_ms=total_ms,
            buffer_fill_ratio=fill_ratio,
            valid_hand_ratio=valid_ratio,
            status=status,
        )

    def release(self) -> None:
        """Giải phóng ST-GCN, MediaPipe Hands và xóa bộ đệm chuỗi."""
        self.extractor.release()
        self.model = None
        self.loaded = False
        self.reset_buffer()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Đã giải phóng tài nguyên ST-GCN.")
