"""
Cấu hình trung tâm cho toàn bộ hệ thống nhận diện cử chỉ tay giải mã Morse (YOLOv8 & ST-GCN).

Mọi ngưỡng (threshold), siêu tham số (hyperparameter) và đường dẫn (pathlib.Path)
được quản lý tập trung tại đây để dễ điều chỉnh từ GUI hoặc chỉnh trực tiếp mà không
phải sửa nhiều file khác nhau.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

# Đường dẫn thư mục gốc của dự án (sử dụng pathlib để tương thích Windows/Linux/macOS)
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Thư mục lưu dữ liệu (giữ nguyên dataset/ cũ để không làm mất ảnh & nhãn YOLO)
DATASET_DIR: Path = BASE_DIR / "dataset"
RAW_IMAGES_DIR: Path = DATASET_DIR / "raw_images"
DATA_YAML_PATH: Path = DATASET_DIR / "data.yaml"

# Cấu trúc dữ liệu mới cho ST-GCN và đánh giá công bằng
DATA_DIR: Path = BASE_DIR / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_LANDMARKS_DIR: Path = DATA_DIR / "landmarks"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"

# Thư mục trọng số mô hình
WEIGHTS_DIR: Path = BASE_DIR / "weights"
YOLO_WEIGHTS_DIR: Path = WEIGHTS_DIR / "yolo"
STGCN_WEIGHTS_DIR: Path = WEIGHTS_DIR / "stgcn"

# Bảo toàn trọng số YOLOv8 đã huấn luyện ở vị trí cũ (runs/detect/hand_morse_model/weights/best.pt)
LEGACY_YOLO_BEST_PATH: Path = (
    BASE_DIR / "runs" / "detect" / "hand_morse_model" / "weights" / "best.pt"
)
# Đường dẫn mặc định mới nếu có copy vào weights/yolo/best.pt
YOLO_BEST_PATH: Path = (
    YOLO_WEIGHTS_DIR / "best.pt"
    if (YOLO_WEIGHTS_DIR / "best.pt").exists()
    else LEGACY_YOLO_BEST_PATH
)
BASE_YOLO_MODEL: Path = BASE_DIR / "yolov8n.pt"

# Đường dẫn trọng số tốt nhất của mô hình ST-GCN
STGCN_BEST_PATH: Path = STGCN_WEIGHTS_DIR / "best_stgcn.pth"

# Thư mục lưu log, kết quả benchmark và biểu đồ
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
LOGS_DIR: Path = OUTPUTS_DIR / "logs"
RESULTS_DIR: Path = OUTPUTS_DIR / "results"

# File lưu cấu hình người dùng chỉnh từ giao diện GUI (Settings Dialog)
USER_SETTINGS_PATH: Path = BASE_DIR / "config" / "user_settings.json"

# Ba lớp cử chỉ chuẩn (giữ cố định thứ tự khớp với file data.yaml và trọng số best.pt cũ)
# 0: fist -> Dấu chấm '.'
# 1: palm -> Dấu gạch '-'
# 2: ok   -> Xác nhận ký tự và thêm dấu cách
CLASSES: List[str] = ["fist", "palm", "ok"]
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}
ID_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASSES)}

# Ánh xạ cố định từ tên cử chỉ sang hành động Morse (dùng chung cho cả YOLOv8 và ST-GCN)
GESTURE_TO_ACTION: Dict[str, str] = {
    "fist": "DOT",      # Nắm tay -> luôn luôn là dấu chấm '.' (không phụ thuộc thời gian giữ)
    "palm": "DASH",     # Xòe tay -> luôn luôn là dấu gạch '-' (không phụ thuộc thời gian giữ)
    "ok": "CONFIRM",    # Giơ OK  -> xác nhận giải mã chuỗi Morse hiện tại & thêm dấu cách
}

# Bảng mã Morse quốc tế (giữ nguyên toàn bộ từ dự án gốc)
MORSE_CODE_DICT: Dict[str, str] = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E",
    "..-.": "F", "--.": "G", "....": "H", "..": "I", ".---": "J",
    "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O",
    ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T",
    "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y",
    "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9",
}

# Các kích thước ảnh YOLOv8 được khuyến nghị để thử nghiệm cân bằng tốc độ/độ chính xác
YOLO_ALLOWED_IMGSZ: List[int] = [320, 416, 640]

# Các độ dài chuỗi thời gian T cho ST-GCN (số frame liên tiếp đưa vào mạng)
STGCN_ALLOWED_SEQ_LEN: List[int] = [16, 24, 32]


@dataclass
class AppSettings:
    """
    Cấu hình có thể thay đổi trực tiếp trên GUI và lưu xuống config/user_settings.json.

    Giải thích các tham số quan trọng:
    - active_model: 'yolov8' hoặc 'stgcn' (CHỈ 1 mô hình chạy tại một thời điểm).
    - device: 'auto' (tự chọn CUDA nếu có, không thì CPU), 'cpu', hoặc 'cuda'.
    - camera_index: Chỉ số webcam trên máy (0 thường là webcam mặc định).
    - camera_width / camera_height: Độ phân giải capture. 640x480 hoặc 1280x720.
      Độ phân giải càng cao -> nét hơn nhưng copy frame & MediaPipe/YOLO tốn CPU hơn.
    - yolo_conf: Ngưỡng tin cậy tối thiểu [0.1 - 0.95]. Mặc định 0.55 để lọc bỏ box nhiễu
      mà vẫn bắt nhạy khi tay hơi nghiêng hoặc ánh sáng yếu.
    - yolo_imgsz: Kích thước ảnh đầu vào cho YOLOv8 (320 / 416 / 640).
      * 320: nhanh nhất trên CPU nhưng dễ sót khi tay ở xa/nhỏ.
      * 416: cân bằng tốt giữa tốc độ (FPS) và độ chính xác.
      * 640: khớp kích thước lúc train, chính xác nhất nhưng chậm hơn trên CPU.
    - yolo_max_det: Số vật thể tối đa YOLO trả về mỗi frame. Đặt = 1 vì mỗi lần chỉ dùng 1 tay,
      giúp giảm chi phí NMS (Non-Maximum Suppression) và tránh nhiễu tay phụ.
    - yolo_half: Bật FP16 (half precision) khi chạy trên GPU NVIDIA hỗ trợ CUDA để tăng tốc ~1.5-2x.
      Tự động tắt khi chạy trên CPU.
    - stgcn_seq_len: Số frame liên tiếp T (16/24/32) trong bộ đệm chuỗi landmark.
      T=24 là mặc định cân bằng (~0.8s ở 30 FPS): đủ ngữ cảnh chuyển động mà phản hồi vẫn nhanh.
    - stgcn_conf: Ngưỡng xác suất Softmax tối thiểu để chấp nhận dự đoán của ST-GCN.
      Dưới ngưỡng này coi như 'unknown' (không xác định) để tránh kích hoạt sai.
    - stgcn_min_valid_ratio: Tỷ lệ frame hợp lệ tối thiểu (có phát hiện bàn tay) trong buffer
      trước khi cho phép ST-GCN phân loại. 0.5 nghĩa là ít nhất 50% số frame có landmark.
    - smoothing_window: Kích thước cửa sổ bầu chọn đa số (majority voting). Ví dụ 5 frame
      gần nhất giúp khử nhấp nháy dự đoán trong 1-2 frame lẻ.
    - smoothing_min_votes: Số phiếu tối thiểu trong cửa sổ để một cử chỉ được xem là ổn định.
      Ví dụ 3/5 phiếu -> cần >=60% đồng thuận mới chốt cử chỉ.
    - release_frames: Số frame liên tiếp không thấy cử chỉ (hoặc thấy cử chỉ khác) để coi là
      người dùng ĐÃ NHẢ TAY (release). Bắt buộc nhả tay trước khi kích hoạt lần tiếp theo.
    - cooldown_sec: Thời gian nghỉ tối thiểu (giây) sau mỗi lần phát tín hiệu Morse (0.35s),
      giúp tránh double-trigger do rung tay ngay sau khi hoàn thành cử chỉ.
    - enable_audio: Bật/tắt tiếng beep phản hồi mã Morse trên Windows (winsound).
    """

    active_model: str = "yolov8"
    device: str = "auto"

    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480

    # Tham số YOLOv8
    yolo_conf: float = 0.55
    yolo_imgsz: int = 416
    yolo_max_det: int = 1
    yolo_half: bool = True

    # Tham số ST-GCN
    stgcn_seq_len: int = 24
    stgcn_conf: float = 0.60
    stgcn_min_valid_ratio: float = 0.50
    stgcn_base_channels: int = 64
    stgcn_dropout: float = 0.25

    # Tham số xử lý trạng thái cử chỉ (dùng chung cho cả 2 mô hình)
    smoothing_window: int = 5
    smoothing_min_votes: int = 3
    release_frames: int = 4
    cooldown_sec: float = 0.35

    # Âm thanh phản hồi
    enable_audio: bool = True

    # Đường dẫn trọng số (lưu dưới dạng chuỗi để dễ serialize JSON)
    yolo_weights: str = field(default_factory=lambda: str(YOLO_BEST_PATH))
    stgcn_weights: str = field(default_factory=lambda: str(STGCN_BEST_PATH))

    def normalized(self) -> "AppSettings":
        """Ép kiểu và giới hạn các giá trị về khoảng an toàn trước khi áp dụng."""
        self.active_model = self.active_model.lower()
        if self.active_model not in ("yolov8", "stgcn"):
            self.active_model = "yolov8"
        self.device = self.device.lower()
        if self.device not in ("auto", "cpu", "cuda"):
            self.device = "auto"
        self.yolo_conf = float(min(0.95, max(0.10, self.yolo_conf)))
        if self.yolo_imgsz not in YOLO_ALLOWED_IMGSZ:
            self.yolo_imgsz = 416
        self.yolo_max_det = max(1, int(self.yolo_max_det))
        if self.stgcn_seq_len not in STGCN_ALLOWED_SEQ_LEN:
            self.stgcn_seq_len = 24
        self.stgcn_conf = float(min(0.95, max(0.10, self.stgcn_conf)))
        self.stgcn_min_valid_ratio = float(min(1.0, max(0.2, self.stgcn_min_valid_ratio)))
        self.smoothing_window = max(1, min(15, int(self.smoothing_window)))
        self.smoothing_min_votes = max(1, min(self.smoothing_window, int(self.smoothing_min_votes)))
        self.release_frames = max(1, min(20, int(self.release_frames)))
        self.cooldown_sec = float(min(3.0, max(0.0, self.cooldown_sec)))
        return self


def ensure_project_dirs() -> None:
    """Tạo sẵn toàn bộ cây thư mục cần thiết nếu chưa tồn tại."""
    for folder in (
        DATA_RAW_DIR,
        DATA_LANDMARKS_DIR,
        DATA_PROCESSED_DIR,
        YOLO_WEIGHTS_DIR,
        STGCN_WEIGHTS_DIR,
        LOGS_DIR,
        RESULTS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def load_settings(path: Path = USER_SETTINGS_PATH) -> AppSettings:
    """Đọc cấu hình từ JSON; nếu đường dẫn trọng số cũ không tồn tại thì fallback theo BASE_DIR."""
    if not path.exists():
        return AppSettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        valid_fields = {k: v for k, v in raw.items() if k in AppSettings.__dataclass_fields__}
        settings = AppSettings(**valid_fields).normalized()
        if not Path(settings.yolo_weights).exists():
            settings.yolo_weights = str(YOLO_BEST_PATH)
        if not Path(settings.stgcn_weights).exists():
            settings.stgcn_weights = str(STGCN_BEST_PATH)
        return settings
    except Exception:
        return AppSettings()


def save_settings(settings: AppSettings, path: Path = USER_SETTINGS_PATH) -> None:
    """Lưu cấu hình người dùng xuống file JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(settings.normalized()), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
