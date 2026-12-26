import os
import torch

# ==========================================
# CẤU HÌNH NHÃN CỬ CHỈ (ACTIONS & LABELS)
# ==========================================
# Quy luật cử chỉ chuẩn theo yêu cầu:
# - dot: Chạm ngón trỏ và ngón cái (Pinch) -> Dấu "."
# - dash: Chụm ngón cái và ngón giữa -> Dấu "_" (hoặc "-")
# - commit: Xòe bàn tay (5 ngón mở rộng) -> Xác nhận chuỗi Morse, dịch thành chữ cái
# - idle: Bàn tay thả lỏng / trạng thái nghỉ (chờ cử chỉ tiếp theo)
# * Khoảng trắng (Space): Sử dụng phím Space trên bàn phím máy tính
ACTIONS = ['dot', 'dash', 'commit', 'idle']
NUM_CLASSES = len(ACTIONS)

LABEL_TO_IDX = {action: idx for idx, action in enumerate(ACTIONS)}
IDX_TO_LABEL = {idx: action for idx, action in enumerate(ACTIONS)}

# ==========================================
# ĐƯỜNG DẪN DỮ LIỆU VÀ MÔ HÌNH
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "morse_bilstm.pth")

# ==========================================
# THAM SỐ THU THẬP DỮ LIỆU
# ==========================================
SEQUENCE_LENGTH = 30        # Số khung hình liên tiếp cho một chuỗi cử chỉ
NUM_SEQUENCES = 35          # Số chuỗi mẫu thu thập cho mỗi cử chỉ khi chạy collect_data
COUNTDOWN_SECONDS = 2       # Thời gian chuẩn bị trước mỗi chuỗi thu thập

# ==========================================
# MEDIAPIPE SETTINGS
# ==========================================
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.6
NUM_LANDMARKS = 21
NUM_COORDS = 3              # x, y, z
INPUT_SIZE = NUM_LANDMARKS * NUM_COORDS  # 63 đặc trưng mỗi frame

# ==========================================
# SIÊU THAM SỐ HUẤN LUYỆN (TRAINING HYPERPARAMS)
# ==========================================
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 16
NUM_EPOCHS = 60
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================
# THAM SỐ ỨNG DỤNG THỜI GIAN THỰC (REAL-TIME APP)
# ==========================================
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.65   # Ngưỡng xác suất tối thiểu để chấp nhận dự đoán (nhạy và chính xác)
COOLDOWN_FRAMES = 12          # Số frame cooldown sau khi ghi nhận một cử chỉ
