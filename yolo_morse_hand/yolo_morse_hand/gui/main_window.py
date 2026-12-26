"""
Cửa sổ Dashboard trung tâm bằng PySide6 điều khiển toàn bộ dự án Hand Morse AI.

Chức năng:
- Chọn và chuyển đổi ĐỘC LẬP giữa YOLOv8 và ST-GCN (không bao giờ chạy song song).
- Hiển thị trực tiếp webcam preview, cử chỉ nhận diện, độ tin cậy, FPS, inference time,
  total latency, thiết bị (CPU/GPU), trạng thái camera & model, chuỗi Morse và văn bản giải mã.
- Các nút điều khiển đầy đủ: START, STOP, RESET, CLEAR TEXT, SWITCH MODEL, SETTINGS,
  DATA COLLECTION, TRAIN ST-GCN, BENCHMARK.
- Chạy Training và Benchmark trong QThread riêng để GUI luôn mượt mà.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from config.settings import (
    BASE_DIR,
    STGCN_BEST_PATH,
    YOLO_BEST_PATH,
    AppSettings,
    load_settings,
    save_settings,
)
from engine.gesture_processor import GestureProcessor
from engine.morse_engine import MorseEngine
from gui.camera_worker import FrameMetricsPayload, RecognitionWorker
from gui.settings_dialog import SettingsDialog
from gui.widgets.stat_card import StatCard
from utils.device import get_device_label, resolve_device


class TaskThread(QThread):
    """QThread chạy tác vụ nền dài hơi (Train ST-GCN hoặc Benchmark) mà không chặn GUI."""

    log_line = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, func: Callable[[Callable[[str], None]], str]) -> None:
        super().__init__()
        self._func = func

    def run(self) -> None:
        try:
            summary = self._func(self.log_line.emit)
            self.finished_ok.emit(summary)
        except Exception as exc:
            self.failed.emit(str(exc))


DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e2e8f0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #121722;
    border: 1px solid #263042;
    border-radius: 10px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #93c5fd;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QPushButton {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 8px 12px;
    font-weight: 600;
    color: #f1f5f9;
}
QPushButton:hover { background-color: #293548; border-color: #475569; }
QPushButton:disabled { color: #64748b; background-color: #161b26; }
QPushButton#btnStart { background-color: #059669; border-color: #10b981; }
QPushButton#btnStart:hover { background-color: #047857; }
QPushButton#btnStop { background-color: #dc2626; border-color: #ef4444; }
QPushButton#btnStop:hover { background-color: #b91c1c; }
QPushButton#btnSwitch { background-color: #2563eb; border-color: #3b82f6; }
QPushButton#btnSwitch:hover { background-color: #1d4ed8; }
QComboBox {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 10px;
    color: #f8fafc;
}
QPlainTextEdit {
    background-color: #0b0f16;
    border: 1px solid #263042;
    border-radius: 6px;
    font-family: "Consolas", monospace;
    font-size: 12px;
    color: #cbd5e1;
}
"""


class MainWindow(QMainWindow):
    """Dashboard điều khiển trung tâm cho YOLOv8 và ST-GCN."""

    def __init__(self, yolo_only: bool = False) -> None:
        super().__init__()
        self.yolo_only = bool(yolo_only)
        title = (
            "Hand Morse AI — YOLOv8"
            if self.yolo_only
            else "Hand Morse AI — YOLOv8 & ST-GCN Independent Dashboard"
        )
        self.setWindowTitle(title)
        self.resize(1240, 780)
        self.setStyleSheet(DARK_STYLE)

        self.settings: AppSettings = load_settings()
        if self.yolo_only:
            self.settings.active_model = "yolov8"
        self.morse_engine = MorseEngine(
            gesture_processor=GestureProcessor(
                smoothing_window=self.settings.smoothing_window,
                smoothing_min_votes=self.settings.smoothing_min_votes,
                release_frames=self.settings.release_frames,
                cooldown_sec=self.settings.cooldown_sec,
            ),
            enable_audio=self.settings.enable_audio,
        )

        self.worker: Optional[RecognitionWorker] = None
        self.task_thread: Optional[TaskThread] = None

        self._build_ui()
        self._refresh_active_model_badge()
        self._append_log(
            f"Sẵn sàng. Mô hình mặc định: {self.settings.active_model.upper()} | "
            f"Thiết bị: {get_device_label(resolve_device(self.settings.device))}"
        )

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(14)

        # ================== CỘT TRÁI: CAMERA + MORSE ==================
        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        # Banner mô hình đang hoạt động
        banner = QHBoxLayout()
        title_lbl = QLabel("HAND MORSE AI")
        title_lbl.setStyleSheet("font-size: 20px; font-weight: 800; color: #f8fafc;")
        self.active_badge = QLabel("ACTIVE: YOLOV8")
        self.active_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.active_badge.setMinimumWidth(200)
        banner.addWidget(title_lbl)
        banner.addStretch(1)
        banner.addWidget(self.active_badge)
        left_col.addLayout(banner)

        # Khung Webcam Preview
        self.video_label = QLabel("Nhấn START để khởi động webcam")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 420)
        self.video_label.setStyleSheet(
            "background-color: #090c12; border: 1px solid #263042; border-radius: 10px; "
            "color: #64748b; font-size: 15px; font-weight: 600;"
        )
        left_col.addWidget(self.video_label, stretch=1)

        # Khu vực hiển thị Morse Sequence & Văn bản giải mã
        morse_title = (
            "Đầu ra Mã Morse (YOLOv8)"
            if self.yolo_only
            else "Đầu ra Mã Morse (Dùng chung cho cả YOLOv8 & ST-GCN)"
        )
        morse_group = QGroupBox(morse_title)
        morse_layout = QVBoxLayout(morse_group)

        self.morse_seq_label = QLabel("Chuỗi Morse:  (trống)")
        self.morse_seq_label.setStyleSheet("font-size: 19px; font-weight: 700; color: #facc15;")
        self.decoded_label = QLabel("Văn bản:  _")
        self.decoded_label.setWordWrap(True)
        self.decoded_label.setStyleSheet("font-size: 20px; font-weight: 700; color: #4ade80;")
        self.gesture_state_label = QLabel("Trạng thái: Sẵn sàng | Fist='.'  Palm='-'  OK=Xác nhận + Space")
        self.gesture_state_label.setStyleSheet("color: #94a3b8; font-size: 12px;")

        morse_layout.addWidget(self.morse_seq_label)
        morse_layout.addWidget(self.decoded_label)
        morse_layout.addWidget(self.gesture_state_label)
        left_col.addWidget(morse_group)

        root.addLayout(left_col, stretch=3)

        # ================== CỘT PHẢI: MODEL, STATS, BUTTONS, LOG ==================
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        # Menu chọn mô hình độc lập
        model_group = QGroupBox(
            "Mô Hình AI (YOLOv8)"
            if self.yolo_only
            else "Chọn Mô Hình AI (Chạy Độc Lập)"
        )
        model_layout = QVBoxLayout(model_group)
        row_sel = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.addItem("YOLOv8 Mode (Bounding Box)", "yolov8")
        if not self.yolo_only:
            self.model_combo.addItem("ST-GCN Mode (MediaPipe 21 Landmarks)", "stgcn")
        idx = self.model_combo.findData(self.settings.active_model)
        if idx >= 0:
            self.model_combo.setCurrentIndex(idx)
        self.btn_switch = QPushButton("SWITCH MODEL")
        self.btn_switch.setObjectName("btnSwitch")
        self.btn_switch.clicked.connect(self._on_switch_model)
        row_sel.addWidget(self.model_combo, stretch=1)
        row_sel.addWidget(self.btn_switch)
        if self.yolo_only:
            self.model_combo.setEnabled(False)
            self.btn_switch.setVisible(False)
        model_layout.addLayout(row_sel)

        self.model_info_lbl = QLabel("Chỉ 1 mô hình chạy tại một thời điểm.")
        self.model_info_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        model_layout.addWidget(self.model_info_lbl)
        right_col.addWidget(model_group)

        # Thẻ KPI thời gian thực
        stats_group = QGroupBox("Chỉ Số Thời Gian Thực")
        grid = QGridLayout(stats_group)
        grid.setSpacing(8)
        self.card_gesture = StatCard("Gesture", "NONE", "#facc15")
        self.card_conf = StatCard("Confidence", "0%", "#38bdf8")
        self.card_fps = StatCard("FPS", "0.0", "#4ade80")
        self.card_inf = StatCard("Inference (ms)", "0.0", "#a78bfa")
        self.card_latency = StatCard("Total Latency (ms)", "0.0", "#fb923c")
        self.card_device = StatCard("Device", get_device_label(resolve_device(self.settings.device)), "#2dd4bf")
        self.card_cam = StatCard("Camera", "Đã dừng", "#94a3b8")
        self.card_model_status = StatCard("Model Status", "Chưa nạp", "#94a3b8")

        grid.addWidget(self.card_gesture, 0, 0)
        grid.addWidget(self.card_conf, 0, 1)
        grid.addWidget(self.card_fps, 1, 0)
        grid.addWidget(self.card_inf, 1, 1)
        grid.addWidget(self.card_latency, 2, 0)
        grid.addWidget(self.card_device, 2, 1)
        grid.addWidget(self.card_cam, 3, 0)
        grid.addWidget(self.card_model_status, 3, 1)
        right_col.addWidget(stats_group)

        # Các nút điều khiển
        ctrl_group = QGroupBox("Điều Khiển")
        ctrl_grid = QGridLayout(ctrl_group)
        ctrl_grid.setSpacing(8)

        self.btn_start = QPushButton("START")
        self.btn_start.setObjectName("btnStart")
        self.btn_stop = QPushButton("STOP")
        self.btn_stop.setObjectName("btnStop")
        self.btn_stop.setEnabled(False)
        self.btn_reset = QPushButton("RESET")
        self.btn_clear = QPushButton("CLEAR TEXT")
        self.btn_settings = QPushButton("SETTINGS")
        self.btn_collect = QPushButton("DATA COLLECTION")
        self.btn_train = QPushButton("TRAIN ST-GCN")
        self.btn_benchmark = QPushButton("BENCHMARK")

        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_reset.clicked.connect(self._on_reset_sequence)
        self.btn_clear.clicked.connect(self._on_clear_text)
        self.btn_settings.clicked.connect(self._on_open_settings)
        self.btn_collect.clicked.connect(self._on_collect_data)
        self.btn_train.clicked.connect(self._on_train_stgcn)
        self.btn_benchmark.clicked.connect(self._on_benchmark)

        ctrl_grid.addWidget(self.btn_start, 0, 0)
        ctrl_grid.addWidget(self.btn_stop, 0, 1)
        ctrl_grid.addWidget(self.btn_reset, 1, 0)
        ctrl_grid.addWidget(self.btn_clear, 1, 1)
        ctrl_grid.addWidget(self.btn_settings, 2, 0)
        if self.yolo_only:
            self.btn_collect.setVisible(False)
            self.btn_train.setVisible(False)
            ctrl_grid.addWidget(self.btn_benchmark, 2, 1)
        else:
            ctrl_grid.addWidget(self.btn_collect, 2, 1)
            ctrl_grid.addWidget(self.btn_train, 3, 0)
            ctrl_grid.addWidget(self.btn_benchmark, 3, 1)
        right_col.addWidget(ctrl_group)

        # Khung log trạng thái
        log_group = QGroupBox("Nhật Ký Hoạt Động")
        log_layout = QVBoxLayout(log_group)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(165)
        log_layout.addWidget(self.log_box)
        right_col.addWidget(log_group, stretch=1)

        root.addLayout(right_col, stretch=2)

    def _append_log(self, msg: str) -> None:
        self.log_box.appendPlainText(msg)

    def _refresh_active_model_badge(self) -> None:
        mode = self.settings.active_model.lower()
        if mode == "yolov8":
            self.active_badge.setText("ACTIVE: YOLOv8")
            self.active_badge.setStyleSheet(
                "background-color: #0ea5e9; color: #082f49; font-weight: 800; "
                "padding: 6px 14px; border-radius: 14px; font-size: 13px;"
            )
            exists = Path(self.settings.yolo_weights).exists()
            self.model_info_lbl.setText(
                f"Trọng số YOLOv8: {'Sẵn sàng' if exists else 'THIẾU'} | imgsz={self.settings.yolo_imgsz} | conf={self.settings.yolo_conf:.2f}"
            )
        else:
            self.active_badge.setText("ACTIVE: ST-GCN")
            self.active_badge.setStyleSheet(
                "background-color: #8b5cf6; color: #ffffff; font-weight: 800; "
                "padding: 6px 14px; border-radius: 14px; font-size: 13px;"
            )
            exists = Path(self.settings.stgcn_weights).exists()
            self.model_info_lbl.setText(
                f"Trọng số ST-GCN: {'Sẵn sàng' if exists else 'Chưa train (cần Data Collection)'} | T={self.settings.stgcn_seq_len}"
            )

    def _is_recognition_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _on_start(self) -> None:
        if self._is_recognition_running():
            return
        self.morse_engine.processor.reset()
        self.worker = RecognitionWorker(self.settings, self.morse_engine)
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.status_changed.connect(self._append_log)
        self.worker.error_occurred.connect(self._on_worker_error)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.card_cam.set_value("Đang mở...", "#facc15")
        self.card_model_status.set_value("Đang tải...", "#facc15")

    def _on_stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
            self.worker = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.card_cam.set_value("Đã dừng", "#94a3b8")
        self.card_model_status.set_value("Đã giải phóng", "#94a3b8")

    def _on_worker_finished(self) -> None:
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def _on_worker_error(self, message: str) -> None:
        self._append_log(f"[LỖI] {message}")
        self.card_cam.set_value("Lỗi", "#f87171")
        self.card_model_status.set_value("Lỗi", "#f87171")
        QMessageBox.warning(self, "Thông báo", message)

    def _on_switch_model(self) -> None:
        selected = str(self.model_combo.currentData())
        was_running = self._is_recognition_running()

        if selected == self.settings.active_model and was_running:
            self._append_log(f"Đang ở chế độ {selected.upper()}.")
            return

        # Dừng hoàn toàn mô hình hiện tại & giải phóng tài nguyên trước khi bật mô hình mới
        if was_running:
            self._append_log(f"Đang dừng {self.settings.active_model.upper()} để chuyển sang {selected.upper()}...")
            self._on_stop()

        self.settings.active_model = selected
        save_settings(self.settings)
        self.morse_engine.processor.reset()
        self._refresh_active_model_badge()
        self._append_log(f"Đã chuyển sang mô hình độc lập: {selected.upper()}")

        if was_running:
            self._on_start()

    def _on_reset_sequence(self) -> None:
        self.morse_engine.reset_sequence()
        self.morse_seq_label.setText("Chuỗi Morse:  (trống)")
        self._append_log("Đã reset chuỗi Morse hiện tại.")

    def _on_clear_text(self) -> None:
        self.morse_engine.clear_text()
        self.decoded_label.setText("Văn bản:  _")
        self._append_log("Đã xóa văn bản đã giải mã.")

    def _on_open_settings(self) -> None:
        dlg = SettingsDialog(self.settings, self, yolo_only=self.yolo_only)
        if dlg.exec():
            self.settings = dlg.get_settings()
            save_settings(self.settings)
            self._refresh_active_model_badge()
            self.card_device.set_value(get_device_label(resolve_device(self.settings.device)))
            if self.worker is not None:
                self.worker.apply_settings(self.settings)
            self._append_log(
                f"Đã lưu cài đặt: imgsz={self.settings.yolo_imgsz}, conf={self.settings.yolo_conf:.2f}, "
                f"seq_len={self.settings.stgcn_seq_len}, cooldown={self.settings.cooldown_sec:.2f}s"
            )

    def _on_collect_data(self) -> None:
        # Tạm dừng webcam chính để tránh xung đột chiếm dụng camera
        if self._is_recognition_running():
            self._on_stop()
        self._append_log("Đang mở công cụ thu thập dữ liệu landmark (nhấn Q để đóng cửa sổ thu thập)...")
        try:
            subprocess.Popen(
                [sys.executable, "-m", "training.collect_data"],
                cwd=str(BASE_DIR),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi", f"Không thể mở công cụ thu thập dữ liệu: {exc}")

    def _on_train_stgcn(self) -> None:
        if self.task_thread is not None and self.task_thread.isRunning():
            QMessageBox.information(self, "Đang chạy", "Một tác vụ nền khác đang chạy, vui lòng đợi hoàn tất.")
            return

        if self._is_recognition_running() and self.settings.active_model == "stgcn":
            self._on_stop()

        self._append_log("=== BẮT ĐẦU HUẤN LUYỆN ST-GCN ===")
        self.btn_train.setEnabled(False)
        self.btn_benchmark.setEnabled(False)

        def _run_train(emit: Callable[[str], None]) -> str:
            from training.train_stgcn import train_stgcn

            report = train_stgcn(
                seq_len=self.settings.stgcn_seq_len,
                base_channels=self.settings.stgcn_base_channels,
                dropout=self.settings.stgcn_dropout,
                preferred_device=self.settings.device,
                progress_cb=emit,
            )
            acc = report["test_metrics"]["accuracy"]
            return f"Huấn luyện ST-GCN xong! Test Accuracy = {acc:.4f}"

        self.task_thread = TaskThread(_run_train)
        self.task_thread.log_line.connect(self._append_log)
        self.task_thread.finished_ok.connect(self._on_task_done)
        self.task_thread.failed.connect(self._on_task_failed)
        self.task_thread.start()

    def _on_benchmark(self) -> None:
        if self.task_thread is not None and self.task_thread.isRunning():
            QMessageBox.information(self, "Đang chạy", "Một tác vụ nền khác đang chạy, vui lòng đợi hoàn tất.")
            return

        if self._is_recognition_running():
            self._on_stop()

        self._append_log("=== BẮT ĐẦU BENCHMARK YOLOv8 vs ST-GCN ===")
        self.btn_train.setEnabled(False)
        self.btn_benchmark.setEnabled(False)

        def _run_bench(emit: Callable[[str], None]) -> str:
            from training.benchmark import run_full_benchmark

            run_full_benchmark(
                yolo_weights=Path(self.settings.yolo_weights),
                stgcn_weights=Path(self.settings.stgcn_weights),
                seq_len=self.settings.stgcn_seq_len,
                conf=self.settings.yolo_conf,
                max_yolo_samples=40,
                progress_cb=emit,
            )
            return "Benchmark hoàn tất! Xem báo cáo tại outputs/results/benchmark_summary.md"

        self.task_thread = TaskThread(_run_bench)
        self.task_thread.log_line.connect(self._append_log)
        self.task_thread.finished_ok.connect(self._on_task_done)
        self.task_thread.failed.connect(self._on_task_failed)
        self.task_thread.start()

    def _on_task_done(self, summary: str) -> None:
        self.btn_train.setEnabled(True)
        self.btn_benchmark.setEnabled(True)
        self._refresh_active_model_badge()
        self._append_log(summary)
        QMessageBox.information(self, "Hoàn tất", summary)

    def _on_task_failed(self, err: str) -> None:
        self.btn_train.setEnabled(True)
        self.btn_benchmark.setEnabled(True)
        self._append_log(f"[LỖI TÁC VỤ] {err}")
        QMessageBox.warning(self, "Không thể hoàn tất", err)

    def _on_frame_ready(self, p: FrameMetricsPayload) -> None:
        pix = QPixmap.fromImage(p.qimage)
        self.video_label.setPixmap(
            pix.scaled(
                self.video_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        )

        self.card_gesture.set_value(p.gesture)
        self.card_conf.set_value(f"{int(p.confidence * 100)}%")
        self.card_fps.set_value(f"{p.fps:.1f}")
        if p.active_model == "ST-GCN":
            self.card_inf.set_value(f"{p.extract_ms:.0f} + {p.inference_ms:.1f}")
        else:
            self.card_inf.set_value(f"{p.inference_ms:.1f}")
        self.card_latency.set_value(f"{p.total_ms:.1f}")
        self.card_device.set_value(p.device_label)
        self.card_cam.set_value(p.camera_status, "#4ade80")
        self.card_model_status.set_value(p.model_status, "#4ade80")

        buf_txt = p.morse_buffer if p.morse_buffer else "(trống)"
        prev_txt = f"  ->  [ {p.preview_char} ]" if p.preview_char else ""
        self.morse_seq_label.setText(f"Chuỗi Morse:  {buf_txt}{prev_txt}")
        self.decoded_label.setText(f"Văn bản:  {p.decoded_text if p.decoded_text else '_'}")
        self.gesture_state_label.setText(f"Trạng thái: {p.state_label}")

    def closeEvent(self, event) -> None:  # noqa: N802
        self._on_stop()
        if self.task_thread is not None and self.task_thread.isRunning():
            self.task_thread.wait(2000)
        event.accept()
