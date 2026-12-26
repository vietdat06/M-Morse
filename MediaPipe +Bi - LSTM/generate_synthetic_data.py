"""
Script tạo dữ liệu giả lập (Synthetic Landmark Sequences)
Mô phỏng tư thế bàn tay chuẩn theo đúng hình học giải phẫu của 5 cử chỉ:
- dot: Đầu ngón cái (4) tiếp xúc đầu ngón trỏ (8)
- dash: Đầu ngón cái (4) tiếp xúc đầu ngón giữa (12)
- commit: 5 ngón xòe rộng (khoảng cách các đầu ngón tới cổ tay xa nhất)
- space: Bàn tay nắm chặt (các đầu ngón co cụm lại gần lòng bàn tay)
- idle: Bàn tay thả lỏng trung tính

Mục đích: Giúp người dùng có thể chạy thử nghiệm toàn bộ luồng huấn luyện
(train.py) và ứng dụng thời gian thực (app.py) ngay lập tức mà chưa bắt buộc
phải thu thập bằng webcam trước!
"""

import io
import os
import sys
import numpy as np

# Đảm bảo in tiếng Việt không bị lỗi encoding trên Windows Console
if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from config import ACTIONS, DATA_DIR, SEQUENCE_LENGTH, NUM_LANDMARKS, NUM_COORDS
from utils import normalize_landmarks


def generate_base_hand_pose(gesture: str) -> np.ndarray:
    """Tạo tọa độ 21 điểm landmarks cơ sở cho từng tư thế cử chỉ."""
    points = np.zeros((NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)

    # Cổ tay (Wrist - Landmark 0)
    points[0] = [0.5, 0.8, 0.0]

    # Ngón cái (Thumb: 1, 2, 3, 4)
    points[1] = [0.42, 0.72, -0.01]
    points[2] = [0.38, 0.65, -0.02]
    points[3] = [0.35, 0.58, -0.02]
    points[4] = [0.34, 0.50, -0.02]

    # Ngón trỏ (Index: 5, 6, 7, 8)
    points[5] = [0.44, 0.52, -0.01]
    points[6] = [0.43, 0.42, -0.02]
    points[7] = [0.42, 0.35, -0.03]
    points[8] = [0.41, 0.28, -0.04]

    # Ngón giữa (Middle: 9, 10, 11, 12)
    points[9] = [0.50, 0.50, 0.0]
    points[10] = [0.50, 0.39, -0.01]
    points[11] = [0.50, 0.30, -0.02]
    points[12] = [0.50, 0.22, -0.03]

    # Ngón áp út (Ring: 13, 14, 15, 16)
    points[13] = [0.56, 0.52, -0.01]
    points[14] = [0.57, 0.42, -0.02]
    points[15] = [0.57, 0.35, -0.03]
    points[16] = [0.57, 0.28, -0.04]

    # Ngón út (Pinky: 17, 18, 19, 20)
    points[17] = [0.62, 0.56, -0.01]
    points[18] = [0.64, 0.48, -0.02]
    points[19] = [0.65, 0.42, -0.02]
    points[20] = [0.66, 0.36, -0.03]

    if gesture == 'dot':
        # Ngón cái (4) chạm ngón trỏ (8)
        points[4] = [0.415, 0.29, -0.03]
        points[8] = [0.415, 0.29, -0.03]

    elif gesture == 'dash':
        # Ngón cái (4) chạm ngón giữa (12)
        points[4] = [0.495, 0.23, -0.02]
        points[12] = [0.495, 0.23, -0.02]

    elif gesture == 'commit':
        # Xòe bàn tay: mở rộng cả 5 ngón tay (Open Hand - Xác nhận dịch ký tự)
        points[4] = [0.28, 0.48, -0.01]
        points[8] = [0.38, 0.20, -0.03]
        points[12] = [0.50, 0.15, -0.02]
        points[16] = [0.62, 0.20, -0.03]
        points[20] = [0.72, 0.28, -0.02]

    elif gesture == 'idle':
        # Bàn tay thả lỏng / nắm nhẹ trung tính (Resting / Neutral Hand)
        points[4] = [0.44, 0.55, 0.05]
        points[8] = [0.45, 0.56, 0.04]
        points[12] = [0.50, 0.55, 0.04]
        points[16] = [0.55, 0.56, 0.04]
        points[20] = [0.60, 0.58, 0.04]

    return points


def generate_synthetic_dataset(num_samples_per_class: int = 50):
    """Sinh tập dữ liệu chuỗi 30 khung hình kèm biến thiên tự nhiên."""
    for action in ACTIONS:
        action_dir = os.path.join(DATA_DIR, action)
        os.makedirs(action_dir, exist_ok=True)

        base_pose = generate_base_hand_pose(action)

        print(f"[SYNTHETIC] Đang sinh {num_samples_per_class} chuỗi mẫu cho lớp: [{action}]...")
        for i in range(num_samples_per_class):
            sequence = []
            # Thêm biến dị vị trí ban đầu của cả bàn tay
            hand_offset = np.random.normal(0, 0.03, (1, 3))
            speed = np.random.uniform(0.8, 1.2)

            for f in range(SEQUENCE_LENGTH):
                # Nhiễu vi mô từng khung hình
                frame_noise = np.random.normal(0, 0.008, base_pose.shape)
                pose_frame = base_pose + hand_offset + frame_noise

                # Chuẩn hóa tọa độ theo thuật toán utils.py
                norm_frame = normalize_landmarks(pose_frame.flatten())
                sequence.append(norm_frame)

            seq_arr = np.array(sequence, dtype=np.float32)
            filepath = os.path.join(action_dir, f"synth_{i:04d}.npy")
            np.save(filepath, seq_arr)

    print(f"\n[THÀNH CÔNG] Đã sinh dữ liệu giả lập mẫu cho {len(ACTIONS)} lớp tại: {DATA_DIR}")


if __name__ == "__main__":
    generate_synthetic_dataset(num_samples_per_class=50)
