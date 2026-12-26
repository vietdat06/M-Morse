"""
Hộp thoại cài đặt (Settings Dialog) cho phép người dùng tinh chỉnh trực tiếp mọi tham số
của YOLOv8, ST-GCN, Camera và bộ xử lý cử chỉ Morse mà không cần sửa code Python.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QSpinBox,
    QVBoxLayout,
)

from config.settings import AppSettings, STGCN_ALLOWED_SEQ_LEN, YOLO_ALLOWED_IMGSZ


class SettingsDialog(QDialog):
    """Form cấu hình đồng bộ hai chiều với AppSettings."""

    def __init__(self, current: AppSettings, parent=None, yolo_only: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Cài Đặt Hệ Thống (YOLOv8)"
            if yolo_only
            else "Cài Đặt Hệ Thống (YOLOv8 & ST-GCN)"
        )
        self.setMinimumWidth(440)
        self._settings = AppSettings(**current.__dict__)

        layout = QVBoxLayout(self)

        # --- Nhóm Phần cứng & Camera ---
        hw_group = QGroupBox("Phần cứng & Webcam")
        hw_form = QFormLayout(hw_group)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda"])
        self.device_combo.setCurrentText(self._settings.device)
        hw_form.addRow("Thiết bị xử lý (CPU/GPU):", self.device_combo)

        self.cam_idx_spin = QSpinBox()
        self.cam_idx_spin.setRange(0, 5)
        self.cam_idx_spin.setValue(self._settings.camera_index)
        hw_form.addRow("Camera Index:", self.cam_idx_spin)

        self.res_combo = QComboBox()
        self.res_combo.addItems(["640x480", "960x540", "1280x720"])
        cur_res = f"{self._settings.camera_width}x{self._settings.camera_height}"
        if self.res_combo.findText(cur_res) >= 0:
            self.res_combo.setCurrentText(cur_res)
        hw_form.addRow("Độ phân giải Camera:", self.res_combo)

        self.audio_check = QCheckBox("Bật âm thanh phản hồi mã Morse (Windows Beep)")
        self.audio_check.setChecked(self._settings.enable_audio)
        hw_form.addRow(self.audio_check)
        layout.addWidget(hw_group)

        # --- Nhóm YOLOv8 ---
        yolo_group = QGroupBox("Cấu hình YOLOv8")
        yolo_form = QFormLayout(yolo_group)

        self.yolo_conf_spin = QDoubleSpinBox()
        self.yolo_conf_spin.setRange(0.10, 0.95)
        self.yolo_conf_spin.setSingleStep(0.05)
        self.yolo_conf_spin.setValue(self._settings.yolo_conf)
        yolo_form.addRow("Ngưỡng tin cậy (Confidence):", self.yolo_conf_spin)

        self.yolo_imgsz_combo = QComboBox()
        for sz in YOLO_ALLOWED_IMGSZ:
            self.yolo_imgsz_combo.addItem(str(sz), sz)
        idx = self.yolo_imgsz_combo.findData(self._settings.yolo_imgsz)
        if idx >= 0:
            self.yolo_imgsz_combo.setCurrentIndex(idx)
        yolo_form.addRow("Kích thước ảnh (imgsz):", self.yolo_imgsz_combo)

        self.yolo_half_check = QCheckBox("Bật FP16 (Half Precision) khi dùng GPU CUDA")
        self.yolo_half_check.setChecked(self._settings.yolo_half)
        yolo_form.addRow(self.yolo_half_check)
        layout.addWidget(yolo_group)

        # --- Nhóm ST-GCN ---
        stgcn_group = QGroupBox("Cấu hình ST-GCN")
        stgcn_form = QFormLayout(stgcn_group)

        self.stgcn_seq_combo = QComboBox()
        for s_len in STGCN_ALLOWED_SEQ_LEN:
            self.stgcn_seq_combo.addItem(str(s_len), s_len)
        idx_s = self.stgcn_seq_combo.findData(self._settings.stgcn_seq_len)
        if idx_s >= 0:
            self.stgcn_seq_combo.setCurrentIndex(idx_s)
        stgcn_form.addRow("Độ dài chuỗi frame (T):", self.stgcn_seq_combo)

        self.stgcn_conf_spin = QDoubleSpinBox()
        self.stgcn_conf_spin.setRange(0.10, 0.95)
        self.stgcn_conf_spin.setSingleStep(0.05)
        self.stgcn_conf_spin.setValue(self._settings.stgcn_conf)
        stgcn_form.addRow("Ngưỡng tin cậy ST-GCN:", self.stgcn_conf_spin)
        if yolo_only:
            stgcn_group.setVisible(False)
        layout.addWidget(stgcn_group)

        # --- Nhóm Gesture State Machine ---
        sm_group = QGroupBox("Xử lý trạng thái cử chỉ (dùng chung)")
        sm_form = QFormLayout(sm_group)

        self.win_spin = QSpinBox()
        self.win_spin.setRange(1, 15)
        self.win_spin.setValue(self._settings.smoothing_window)
        sm_form.addRow("Cửa sổ làm mượt (frames):", self.win_spin)

        self.votes_spin = QSpinBox()
        self.votes_spin.setRange(1, 15)
        self.votes_spin.setValue(self._settings.smoothing_min_votes)
        sm_form.addRow("Số phiếu tối thiểu (votes):", self.votes_spin)

        self.release_spin = QSpinBox()
        self.release_spin.setRange(1, 20)
        self.release_spin.setValue(self._settings.release_frames)
        sm_form.addRow("Frame nhả tay (release):", self.release_spin)

        self.cooldown_spin = QDoubleSpinBox()
        self.cooldown_spin.setRange(0.0, 3.0)
        self.cooldown_spin.setSingleStep(0.05)
        self.cooldown_spin.setValue(self._settings.cooldown_sec)
        sm_form.addRow("Cooldown (giây):", self.cooldown_spin)
        layout.addWidget(sm_group)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_settings(self) -> AppSettings:
        """Lấy cấu hình đã chỉnh sửa và chuẩn hóa về khoảng hợp lệ."""
        w_str, h_str = self.res_combo.currentText().split("x")
        self._settings.device = self.device_combo.currentText()
        self._settings.camera_index = self.cam_idx_spin.value()
        self._settings.camera_width = int(w_str)
        self._settings.camera_height = int(h_str)
        self._settings.enable_audio = self.audio_check.isChecked()

        self._settings.yolo_conf = self.yolo_conf_spin.value()
        self._settings.yolo_imgsz = int(self.yolo_imgsz_combo.currentData())
        self._settings.yolo_half = self.yolo_half_check.isChecked()

        self._settings.stgcn_seq_len = int(self.stgcn_seq_combo.currentData())
        self._settings.stgcn_conf = self.stgcn_conf_spin.value()

        self._settings.smoothing_window = self.win_spin.value()
        self._settings.smoothing_min_votes = self.votes_spin.value()
        self._settings.release_frames = self.release_spin.value()
        self._settings.cooldown_sec = self.cooldown_spin.value()
        return self._settings.normalized()
