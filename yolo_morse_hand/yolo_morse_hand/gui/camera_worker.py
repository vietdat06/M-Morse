"""
Luồng xử lý webcam & suy luận AI nền (QThread) cho PySide6.

Điểm tối ưu hóa then chốt:
1. `LatestFrameGrabber`: đọc webcam trên luồng riêng và CHỈ giữ lại khung hình MỚI NHẤT
   (loại bỏ frame cũ), ngăn hàng đợi bị nghẽn và giảm độ trễ thực tế.
2. Tách biệt tuyệt đối 2 chế độ:
   - `active_model == 'yolov8'`: chỉ tạo `YOLODetector`, KHÔNG chạm tới ST-GCN/MediaPipe.
   - `active_model == 'stgcn'` : chỉ tạo `STGCNInferencePipeline`, KHÔNG chạm tới YOLOv8.
3. Toàn bộ suy luận chạy ngoài luồng GUI -> giao diện không bao giờ bị đơ.
4. Cả 2 mô hình đều đưa cử chỉ thô về CÙNG một `MorseEngine` dùng chung.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from config.settings import AppSettings
from engine.morse_engine import MorseEngine
from models.stgcn_model import HAND_EDGES
from utils.logger import get_logger
from utils.metrics import RollingTimer

logger = get_logger("CameraWorker")


class LatestFrameGrabber:
    """
    Bộ đọc camera bất đồng bộ chỉ giữ duy nhất 1 frame mới nhất trong bộ nhớ.
    Giúp các mô hình chạy chậm trên CPU không bị trễ dây chuyền do đọc lại frame cũ trong buffer OpenCV.
    """

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self.camera_index = int(camera_index)
        self.width = int(width)
        self.height = int(height)

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_seq: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        while self._running and self._cap is not None:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            with self._lock:
                self._latest_frame = frame
                self._latest_seq += 1

    def get_latest(self, last_seq: int) -> tuple[Optional[np.ndarray], int]:
        """Lấy frame mới nhất nếu khác `last_seq`; nếu chưa có frame mới trả về None."""
        with self._lock:
            if self._latest_frame is None or self._latest_seq == last_seq:
                return None, last_seq
            return self._latest_frame.copy(), self._latest_seq

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


@dataclass
class FrameMetricsPayload:
    """Gói dữ liệu telemetry gửi từ CameraWorker lên MainWindow mỗi frame."""

    qimage: QImage
    active_model: str
    gesture: str
    confidence: float
    fps: float
    inference_ms: float
    total_ms: float
    extract_ms: float
    morse_buffer: str
    preview_char: str
    decoded_text: str
    state_label: str
    device_label: str
    camera_status: str
    model_status: str
    buffer_ratio: float


class RecognitionWorker(QThread):
    """QThread thực thi DUY NHẤT mô hình đang được chọn (YOLOv8 hoặc ST-GCN)."""

    frame_ready = Signal(object)     # FrameMetricsPayload
    status_changed = Signal(str)     # Thông báo trạng thái / log ngắn
    error_occurred = Signal(str)     # Lỗi camera hoặc thiếu weights

    def __init__(self, settings: AppSettings, morse_engine: MorseEngine) -> None:
        super().__init__()
        self.settings = settings
        self.morse_engine = morse_engine
        self._stop_event = threading.Event()
        self._params_lock = threading.Lock()
        self._detector = None
        self._mode = settings.active_model.lower()

    def stop(self) -> None:
        """Yêu cầu dừng vòng lặp camera & giải phóng mô hình an toàn."""
        self._stop_event.set()

    def apply_settings(self, new_settings: AppSettings) -> None:
        """Cập nhật ngưỡng thời gian thực mà không cần khởi động lại worker."""
        with self._params_lock:
            self.settings = new_settings
            self.morse_engine.enable_audio = new_settings.enable_audio
            self.morse_engine.processor.update_params(
                smoothing_window=new_settings.smoothing_window,
                smoothing_min_votes=new_settings.smoothing_min_votes,
                release_frames=new_settings.release_frames,
                cooldown_sec=new_settings.cooldown_sec,
            )
            if self._detector is not None:
                if self._mode == "yolov8":
                    self._detector.update_runtime_params(
                        conf=new_settings.yolo_conf,
                        imgsz=new_settings.yolo_imgsz,
                        max_det=new_settings.yolo_max_det,
                    )
                elif self._mode == "stgcn":
                    self._detector.update_runtime_params(
                        seq_len=new_settings.stgcn_seq_len,
                        conf_threshold=new_settings.stgcn_conf,
                        min_valid_ratio=new_settings.stgcn_min_valid_ratio,
                    )

    def _draw_yolo_overlay(self, frame: np.ndarray, gesture: Optional[str], conf: float, bbox) -> None:
        if bbox is None or not gesture:
            return
        x1, y1, x2, y2 = bbox
        color = (0, 235, 130)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{gesture.upper()} {int(conf * 100)}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), color, -1)
        cv2.putText(frame, label, (x1 + 5, max(th, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (10, 15, 20), 2)

    def _draw_stgcn_overlay(self, frame: np.ndarray, pixel_lms: Optional[np.ndarray], buffer_ratio: float) -> None:
        if pixel_lms is not None:
            for p1, p2 in HAND_EDGES:
                pt1 = (int(pixel_lms[p1, 0]), int(pixel_lms[p1, 1]))
                pt2 = (int(pixel_lms[p2, 0]), int(pixel_lms[p2, 1]))
                cv2.line(frame, pt1, pt2, (255, 200, 40), 2)
            for i in range(len(pixel_lms)):
                cv2.circle(frame, (int(pixel_lms[i, 0]), int(pixel_lms[i, 1])), 3, (80, 255, 140), -1)

        # Thanh nhỏ góc trên trái thể hiện mức đầy của buffer T frame
        bar_w = 180
        cv2.rectangle(frame, (12, 12), (12 + bar_w, 24), (40, 45, 58), -1)
        fill_w = int(bar_w * min(1.0, max(0.0, buffer_ratio)))
        cv2.rectangle(frame, (12, 12), (12 + fill_w, 24), (56, 189, 248), -1)
        cv2.putText(frame, f"Buffer: {int(buffer_ratio * 100)}%", (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 235, 255), 1)

    def _to_qimage(self, frame_bgr: np.ndarray) -> QImage:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        return QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()

    def run(self) -> None:
        grabber: Optional[LatestFrameGrabber] = None
        fps_timer = RollingTimer(window_size=25)
        inf_timer = RollingTimer(window_size=25)
        ext_timer = RollingTimer(window_size=25)

        try:
            # 1. Nạp ĐÚNG 1 mô hình duy nhất theo chế độ đã chọn
            if self._mode == "yolov8":
                from models.yolo_detector import YOLODetector

                self.status_changed.emit("Đang tải mô hình YOLOv8...")
                detector = YOLODetector(
                    weights_path=self.settings.yolo_weights,
                    conf=self.settings.yolo_conf,
                    imgsz=self.settings.yolo_imgsz,
                    max_det=self.settings.yolo_max_det,
                    preferred_device=self.settings.device,
                    use_fp16=self.settings.yolo_half,
                )
                detector.load()
                self._detector = detector
                device_label = detector.device_label
                model_status = f"Đã tải ({detector.model_size_mb:.1f} MB)"
            else:
                from models.stgcn_inference import STGCNInferencePipeline

                self.status_changed.emit("Đang tải mô hình ST-GCN + MediaPipe Hands...")
                detector = STGCNInferencePipeline(
                    weights_path=self.settings.stgcn_weights,
                    seq_len=self.settings.stgcn_seq_len,
                    conf_threshold=self.settings.stgcn_conf,
                    min_valid_ratio=self.settings.stgcn_min_valid_ratio,
                    preferred_device=self.settings.device,
                )
                detector.load()
                self._detector = detector
                device_label = detector.device_label
                model_status = f"Đã tải ({detector.model_size_mb:.2f} MB)"

            # 2. Mở camera với LatestFrameGrabber
            self.status_changed.emit("Đang khởi động webcam...")
            grabber = LatestFrameGrabber(
                camera_index=self.settings.camera_index,
                width=self.settings.camera_width,
                height=self.settings.camera_height,
            )
            if not grabber.open():
                raise RuntimeError(
                    f"Không thể mở webcam (index={self.settings.camera_index}). "
                    "Hãy kiểm tra camera không bị ứng dụng khác chiếm dụng."
                )

            self.morse_engine.processor.reset()
            self.status_changed.emit(f"Đang chạy độc lập chế độ {self._mode.upper()} trên {device_label}.")

            last_seq = -1
            while not self._stop_event.is_set():
                frame, new_seq = grabber.get_latest(last_seq)
                if frame is None:
                    time.sleep(0.004)
                    continue
                last_seq = new_seq

                frame = cv2.flip(frame, 1)
                loop_t0 = time.perf_counter()

                raw_gesture: Optional[str] = None
                conf = 0.0
                inf_ms = 0.0
                ext_ms = 0.0
                buffer_ratio = 1.0

                if self._mode == "yolov8":
                    res = self._detector.predict(frame)
                    raw_gesture = res.gesture
                    conf = res.confidence
                    inf_ms = res.inference_ms
                    self._draw_yolo_overlay(frame, res.gesture, res.confidence, res.bbox)
                else:
                    res = self._detector.predict(frame)
                    raw_gesture = res.gesture
                    conf = res.confidence
                    ext_ms = res.extract_ms
                    inf_ms = res.inference_ms
                    buffer_ratio = res.buffer_fill_ratio
                    self._draw_stgcn_overlay(frame, res.pixel_landmarks, res.buffer_fill_ratio)

                # Đưa cử chỉ thô vào MorseEngine dùng chung
                _, event = self.morse_engine.process_raw_gesture(raw_gesture)

                total_ms = (time.perf_counter() - loop_t0) * 1000.0
                fps_timer.add_ms(total_ms)
                inf_timer.add_ms(inf_ms)
                ext_timer.add_ms(ext_ms)

                gesture_display = (raw_gesture or event.smoothed_gesture or "none").upper()
                payload = FrameMetricsPayload(
                    qimage=self._to_qimage(frame),
                    active_model=self._mode.upper(),
                    gesture=gesture_display,
                    confidence=conf,
                    fps=fps_timer.fps,
                    inference_ms=inf_timer.avg_ms,
                    total_ms=fps_timer.avg_ms,
                    extract_ms=ext_timer.avg_ms,
                    morse_buffer=self.morse_engine.morse_buffer,
                    preview_char=self.morse_engine.get_preview_char(),
                    decoded_text=self.morse_engine.decoded_sentence,
                    state_label=f"{self.morse_engine.last_action_desc} | {event.state_label}",
                    device_label=device_label,
                    camera_status="Đang hoạt động",
                    model_status=model_status,
                    buffer_ratio=buffer_ratio,
                )
                self.frame_ready.emit(payload)

        except Exception as exc:
            logger.exception("Lỗi trong RecognitionWorker")
            self.error_occurred.emit(str(exc))
        finally:
            if grabber is not None:
                grabber.release()
            if self._detector is not None:
                try:
                    self._detector.release()
                except Exception:
                    pass
                self._detector = None
            self.status_changed.emit(f"Đã dừng và giải phóng tài nguyên {self._mode.upper()}.")
