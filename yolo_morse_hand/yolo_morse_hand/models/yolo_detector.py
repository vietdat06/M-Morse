"""
Bộ nhận diện cử chỉ tay bằng YOLOv8 đã tối ưu hóa thời gian thực (Model A).

Các tối ưu hóa chính đã áp dụng:
1. Giới hạn `max_det=1` khi chỉ mong đợi 1 bàn tay -> giảm chi phí NMS.
2. Cho phép chọn `imgsz` linh hoạt (320 / 416 / 640) để cân bằng FPS và độ chính xác.
3. Tự động dùng GPU CUDA nếu có và fallback về CPU nếu máy không có GPU.
4. Hỗ trợ FP16 (`half=True`) trên GPU NVIDIA tương thích để tăng tốc suy luận.
5. Warmup mô hình ngay khi tải để frame đầu tiên không bị trễ bất thường.
6. Không vẽ đè hay copy khung hình thừa bên trong detector (trả về bbox thô để GUI vẽ).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

from config.settings import CLASSES
from utils.device import get_device_label, resolve_device, supports_fp16
from utils.logger import get_logger
from utils.metrics import file_size_mb

logger = get_logger("YOLODetector")


@dataclass
class YOLODetectionResult:
    """Kết quả dự đoán của YOLOv8 trên một frame."""

    gesture: Optional[str]                    # 'fist', 'palm', 'ok' hoặc None
    confidence: float                         # Điểm tin cậy [0.0..1.0]
    bbox: Optional[Tuple[int, int, int, int]] # (x1, y1, x2, y2) theo pixel ảnh gốc
    inference_ms: float                       # Thời gian suy luận mô hình (ms)
    total_ms: float                           # Tổng thời gian tiền xử lý + suy luận + hậu xử lý (ms)


class YOLODetector:
    """Wrapper tối ưu cho mô hình YOLOv8n nhận diện 3 cử chỉ tay (Bounding Box)."""

    def __init__(
        self,
        weights_path: str | Path,
        conf: float = 0.55,
        imgsz: int = 416,
        max_det: int = 1,
        preferred_device: str = "auto",
        use_fp16: bool = True,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.max_det = max(1, int(max_det))
        self.device: torch.device = resolve_device(preferred_device)
        self.device_arg = 0 if self.device.type == "cuda" else "cpu"
        self.half = supports_fp16(self.device, use_fp16)
        self.device_label = get_device_label(self.device) + (" [FP16]" if self.half else " [FP32]")

        self.model: Optional[YOLO] = None
        self.loaded: bool = False
        self.model_size_mb: float = 0.0

    def load(self) -> None:
        """Tải trọng số YOLOv8 và chạy warmup 1 frame giả để ổn định thời gian suy luận."""
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy trọng số YOLOv8 tại: {self.weights_path}"
            )

        logger.info(
            f"Đang tải YOLOv8: {self.weights_path.name} | device={self.device_label} | imgsz={self.imgsz} | conf={self.conf}"
        )
        self.model = YOLO(str(self.weights_path))
        self.model_size_mb = file_size_mb(self.weights_path)

        # Warmup trên ảnh đen nhỏ để PyTorch/Ultralytics khởi tạo kernel/graph trước
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        extra = {"half": True} if self.half else {}
        self.model.predict(
            source=dummy,
            imgsz=self.imgsz,
            conf=self.conf,
            max_det=self.max_det,
            device=self.device_arg,
            verbose=False,
            **extra,
        )
        self.loaded = True
        logger.info("Đã tải và warmup YOLOv8 thành công.")

    def update_runtime_params(self, conf: float, imgsz: int, max_det: int = 1) -> None:
        """Cập nhật ngưỡng tin cậy / imgsz / max_det khi người dùng chỉnh trong Settings."""
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.max_det = max(1, int(max_det))

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray) -> YOLODetectionResult:
        """
        Chạy suy luận YOLOv8 trực tiếp trên frame BGR từ OpenCV (tránh convert BGR->RGB thừa).
        """
        if not self.loaded or self.model is None:
            raise RuntimeError("YOLODetector chưa được gọi load().")

        t0 = time.perf_counter()
        extra = {"half": True} if self.half else {}
        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            max_det=self.max_det,
            device=self.device_arg,
            verbose=False,
            stream=False,
            **extra,
        )
        t_end = time.perf_counter()
        total_ms = (t_end - t0) * 1000.0

        gesture: Optional[str] = None
        best_conf = 0.0
        best_box: Optional[Tuple[int, int, int, int]] = None
        inference_ms = total_ms

        if results:
            res = results[0]
            # Lấy thời gian inference thuần từ Ultralytics speed dict nếu có
            speed = getattr(res, "speed", None)
            if isinstance(speed, dict) and "inference" in speed:
                inference_ms = float(speed["inference"])

            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                # max_det=1 nhưng vẫn chọn box có conf cao nhất để an toàn
                confs = boxes.conf.detach().cpu().numpy()
                best_idx = int(np.argmax(confs))
                conf_val = float(confs[best_idx])
                cls_id = int(boxes.cls[best_idx].item())
                if conf_val >= self.conf and 0 <= cls_id < len(CLASSES):
                    gesture = CLASSES[cls_id]
                    best_conf = conf_val
                    xyxy = boxes.xyxy[best_idx].detach().cpu().numpy().astype(int)
                    best_box = (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]))

        return YOLODetectionResult(
            gesture=gesture,
            confidence=best_conf,
            bbox=best_box,
            inference_ms=inference_ms,
            total_ms=total_ms,
        )

    def release(self) -> None:
        """Giải phóng bộ nhớ mô hình và CUDA cache (nếu có) khi chuyển sang ST-GCN."""
        self.model = None
        self.loaded = False
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Đã giải phóng tài nguyên YOLOv8.")
