import os

# Đường dẫn thư mục gốc dự án
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Cấu hình thư mục Dataset
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RAW_IMAGES_DIR = os.path.join(DATASET_DIR, "raw_images")
YOLO_DATA_DIR = os.path.join(DATASET_DIR, "yolo_format")
DATA_YAML_PATH = os.path.join(DATASET_DIR, "data.yaml")

# Danh sách cử chỉ bàn tay (Hand Gesture Classes) - 3 cử chỉ tinh gọn:
CLASSES = [
    "fist",      # Nắm tay        -> Mã Morse: Dấu chấm '.' ngắn
    "palm",      # Xòe 5 ngón tay -> Mã Morse: Dấu gạch '-' dài
    "ok"         # Giơ OK         -> Xác nhận chữ (dấu cách/kết thúc ký tự -> hiện chữ)
]

# Ánh xạ từ cử chỉ sang hành động Morse
GESTURE_TO_ACTION = {
    "fist": "DOT",          # Thêm dấu chấm '.'
    "palm": "DASH",         # Thêm dấu gạch '-'
    "ok": "CONFIRM"         # Xác nhận dịch cụm morse thành chữ cái (hoặc thêm dấu cách từ)
}

# Bảng mã Morse quốc tế
MORSE_CODE_DICT = {
    '.-': 'A', '-...': 'B', '-.-.': 'C', '-..': 'D', '.': 'E',
    '..-.': 'F', '--.': 'G', '....': 'H', '..': 'I', '.---': 'J',
    '-.-': 'K', '.-..': 'L', '--': 'M', '-.': 'N', '---': 'O',
    '.--.': 'P', '--.-': 'Q', '.-.': 'R', '...': 'S', '-': 'T',
    '..-': 'U', '...-': 'V', '.--': 'W', '-..-': 'X', '-.--': 'Y',
    '--..': 'Z',
    '-----': '0', '.----': '1', '..---': '2', '...--': '3', '....-': '4',
    '.....': '5', '-....': '6', '--...': '7', '---..': '8', '----.': '9'
}

# Cấu hình thời gian & độ nhạy khi nhận diện thời gian thực (Realtime)
CONFIDENCE_THRESHOLD = 0.55  # Độ tin cậy tối thiểu của YOLO để chấp nhận nhận diện
HOLD_TIME_TRIGGER = 0.65     # Cần giữ cử chỉ tối thiểu 0.65s để kích hoạt lệnh
COOLDOWN_TIME = 0.6          # Thời gian chờ sau khi kích hoạt để không bị spam liên tục

# Đường dẫn file mô hình sau khi huấn luyện xong
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "runs", "detect", "hand_morse_model", "weights", "best.pt")
# Mô hình dự phòng ban đầu để test
BASE_YOLO_MODEL = "yolov8n.pt"  # Bản nano siêu nhẹ, tải tự động
