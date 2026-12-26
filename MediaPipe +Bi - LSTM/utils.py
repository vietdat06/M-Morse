"""
Module tiện ích: Trích xuất & chuẩn hóa Hand Landmarks từ MediaPipe,
và vẽ giao diện Head-Up Display (HUD) chuyên nghiệp trên OpenCV.
"""

import cv2
import numpy as np
import mediapipe as mp
from config import (
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    NUM_LANDMARKS,
    NUM_COORDS,
    INPUT_SIZE
)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def create_hand_detector():
    """Khởi tạo đối tượng nhận diện bàn tay MediaPipe Hands."""
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_NUM_HANDS,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE
    )


def extract_landmarks(hand_landmarks) -> np.ndarray:
    """
    Trích xuất 21 điểm landmarks (x, y, z) từ MediaPipe Hand Landmarks.
    Trả về numpy array 1D shape (63,).
    """
    if hand_landmarks is None:
        return np.zeros(INPUT_SIZE, dtype=np.float32)

    raw_coords = []
    for lm in hand_landmarks.landmark:
        raw_coords.extend([lm.x, lm.y, lm.z])
    return np.array(raw_coords, dtype=np.float32)


def normalize_landmarks(raw_landmarks: np.ndarray) -> np.ndarray:
    """
    Chuẩn hóa tọa độ bàn tay:
    1. Tịnh tiến (Translation Invariant): Gốc tọa độ chuyển về cổ tay (Landmark 0).
    2. Co giãn (Scale Invariant): Chia cho khoảng cách từ cổ tay (0) đến khớp gốc ngón giữa (9).
    Điều này giúp mô hình nhận diện chính xác bất kể tay ở góc nào hay xa/gần camera.
    """
    if raw_landmarks is None or np.all(raw_landmarks == 0):
        return np.zeros(INPUT_SIZE, dtype=np.float32)

    points = raw_landmarks.reshape((NUM_LANDMARKS, NUM_COORDS)).copy()

    # Bước 1: Trừ tọa độ cổ tay (Landmark 0)
    wrist = points[0].copy()
    points = points - wrist

    # Bước 2: Chuẩn hóa theo kích thước bàn tay
    hand_scale = np.linalg.norm(points[9])
    if hand_scale > 1e-6:
        points = points / hand_scale

    return points.flatten().astype(np.float32)


def draw_styled_landmarks(frame: np.ndarray, hand_landmarks):
    """Vẽ khung xương bàn tay với màu sắc nổi bật."""
    if hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            list(mp_hands.HAND_CONNECTIONS),
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )


def detect_hand_gesture_rules(hand_landmarks) -> tuple:
    """
    Phân tích trực tiếp hình học 3D của các khớp ngón tay theo quy luật:
    - 'dot'   : Chạm ngón trỏ và ngón cái (Pinch: landmark 4 chạm landmark 8) -> Dấu '.'
    - 'dash'  : Chụm ngón cái và ngón giữa (landmark 4 chạm landmark 12) -> Dấu '_'
    - 'commit': Xòe bàn tay (cả 5 ngón mở rộng, không chụm ngón nào) -> Xác nhận dịch ký tự
    - 'idle'  : Bàn tay thả lỏng / nắm tay / trạng thái chờ
    Trả về: (gesture_name: str, confidence: float)
    """
    if hand_landmarks is None:
        return "idle", 0.0

    if hasattr(hand_landmarks, 'landmark'):
        pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)
    elif isinstance(hand_landmarks, np.ndarray):
        if hand_landmarks.size == 63:
            pts = hand_landmarks.reshape((21, 3))
        elif hand_landmarks.shape == (21, 3):
            pts = hand_landmarks
        else:
            return "idle", 0.0
    else:
        return "idle", 0.0

    # Tính tỷ lệ chuẩn hóa bàn tay (khoảng cách cổ tay [0] đến gốc ngón giữa [9])
    scale = np.linalg.norm(pts[9] - pts[0])
    if scale < 1e-4:
        return "idle", 0.0

    # Khoảng cách chuẩn hóa giữa các đầu ngón tay
    # Ngón cái (4), Ngón trỏ (8), Ngón giữa (12)
    d_ti = float(np.linalg.norm(pts[4] - pts[8]) / scale)   # Thumb - Index
    d_tm = float(np.linalg.norm(pts[4] - pts[12]) / scale)  # Thumb - Middle

    # Kiểm tra độ duỗi thẳng của 4 ngón dài (trỏ, giữa, áp út, út)
    ext_idx = np.linalg.norm(pts[8] - pts[0]) > np.linalg.norm(pts[6] - pts[0])
    ext_mid = np.linalg.norm(pts[12] - pts[0]) > np.linalg.norm(pts[10] - pts[0])
    ext_rng = np.linalg.norm(pts[16] - pts[0]) > np.linalg.norm(pts[14] - pts[0])
    ext_pnk = np.linalg.norm(pts[20] - pts[0]) > np.linalg.norm(pts[18] - pts[0])

    curled_count = sum([not ext_idx, not ext_mid, not ext_rng, not ext_pnk])

    # 1. QUY LUẬT XÒE BÀN TAY (COMMIT / XÁC NHẬN):
    # Cả 4 ngón tay đều duỗi thẳng mở rộng, ngón cái mở xa và KHÔNG chạm ngón trỏ hoặc ngón giữa
    if curled_count == 0 and d_ti > 0.38 and d_tm > 0.38:
        conf = min(0.99, max(0.85, 0.70 + (d_ti + d_tm) * 0.15))
        return "commit", float(conf)

    # 2. BÀN TAY NẮM CHẶT HOẶC THẢ LỎNG (IDLE / NGHỈ):
    # Nếu từ 3 ngón trở lên bị gập sâu vào lòng bàn tay (nắm tay / nghỉ)
    if curled_count >= 3:
        return "idle", 0.0

    # 3. QUY LUẬT CHẠM NGÓN TRỎ VÀ NGÓN CÁI (DOT / DẤU "."):
    # Đầu ngón cái và đầu ngón trỏ chạm sát nhau, và cách xa ngón giữa
    if d_ti < 0.32 and d_ti < d_tm * 0.80:
        conf = min(0.99, max(0.80, 1.0 - (d_ti / 0.35) * 0.3))
        return "dot", float(conf)

    # 4. QUY LUẬT CHỤM NGÓN CÁI VÀ NGÓN GIỮA (DASH / DẤU "_"):
    # Đầu ngón cái và đầu ngón giữa chạm sát nhau, và cách xa ngón trỏ
    if d_tm < 0.32 and d_tm < d_ti * 0.80:
        conf = min(0.99, max(0.80, 1.0 - (d_tm / 0.35) * 0.3))
        return "dash", float(conf)

    # Mặc định: Trạng thái chờ trung tính
    return "idle", 0.0


def draw_hud(
    frame: np.ndarray,
    predicted_class: str,
    confidence: float,
    threshold: float,
    morse_buffer: str,
    preview_char: str,
    decoded_text: str,
    status_text: str = "READY",
    flash_active: bool = False
) -> np.ndarray:
    """
    Vẽ giao diện hiển thị thông tin trực quan (HUD) trên khung hình:
    - Bảng thông tin cử chỉ, trạng thái máy FSM & thanh độ tin cậy riêng biệt (không đè chữ)
    - Hộp hiển thị bộ đệm Morse & xem trước ký tự sắp dịch
    - Dòng chữ đã dịch
    - Dải phím tắt và quy tắc cử chỉ responsive theo độ phân giải
    - Hiệu ứng chớp viền khi vừa ghi nhận một ký hiệu
    """
    h, w, _ = frame.shape
    overlay = frame.copy()

    card_margin = 15
    top_bar_height = 125
    bottom_bar_height = 110

    # 1. Bảng điều khiển trên đỉnh (Top HUD Card)
    cv2.rectangle(overlay, (card_margin, card_margin),
                  (w - card_margin, card_margin + top_bar_height), (20, 24, 32), -1)

    # 2. Bảng điều khiển đáy (Bottom HUD Card)
    cv2.rectangle(overlay, (card_margin, h - bottom_bar_height - card_margin),
                  (w - card_margin, h - card_margin), (20, 24, 32), -1)

    # Hòa trộn layer mờ kính tối (Dark Glassmorphism)
    alpha = 0.82
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # Viền trang trí của các card
    card_border_color = (0, 255, 120) if flash_active else (70, 85, 105)
    border_thickness = 2 if flash_active else 1
    cv2.rectangle(frame, (card_margin, card_margin),
                  (w - card_margin, card_margin + top_bar_height), card_border_color, border_thickness)
    cv2.rectangle(frame, (card_margin, h - bottom_bar_height - card_margin),
                  (w - card_margin, h - card_margin), card_border_color, border_thickness)

    # ================= BỐ CỤC TOP CARD =================
    color_map = {
        'dot': (0, 235, 120),       # Xanh lá: Chạm ngón trỏ & cái (.)
        'dash': (255, 175, 50),     # Cam sáng: Chụm ngón giữa & cái (_)
        'commit': (0, 220, 255),    # Xanh dương sáng: Xòe bàn tay (Xác nhận)
        'idle': (160, 170, 180)     # Xám bạc: Chờ thao tác
    }
    gesture_name_map = {
        'dot': 'CHAM NGON TRO [ . ]',
        'dash': 'CHUM NGON GIUA [ _ ]',
        'commit': 'XOE TAY (XAC NHAN)',
        'idle': 'CHO THAO TAC (IDLE)'
    }
    gesture_color = color_map.get(predicted_class, (255, 255, 255))
    display_gesture_name = gesture_name_map.get(predicted_class, predicted_class.upper())

    # Tính toán kích thước responsive cho hộp Morse Buffer bên phải
    if w >= 1000:
        morse_box_w = 330
        font_title = 0.70
        font_sub = 0.55
    elif w >= 800:
        morse_box_w = 280
        font_title = 0.65
        font_sub = 0.50
    else:
        morse_box_w = 230
        font_title = 0.58
        font_sub = 0.46

    morse_box_x = max(w - card_margin - morse_box_w - 10, int(w * 0.55))
    morse_box_y = card_margin + 10
    morse_box_h = top_bar_height - 20

    # ----- CỘT TRÁI (3 HÀNG RIÊNG BIỆT - KHÔNG CHỒNG ĐÈ) -----
    # Hàng 1: Tên Cử chỉ
    cv2.putText(frame, "CU CHI:", (card_margin + 15, card_margin + 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 180, 195), 1, cv2.LINE_AA)
    cv2.putText(frame, display_gesture_name, (card_margin + 105, card_margin + 34),
                cv2.FONT_HERSHEY_SIMPLEX, font_title, gesture_color, 2, cv2.LINE_AA)

    # Hàng 2: Trạng thái FSM (State Machine Status) - Nằm trên hàng riêng
    status_color = (0, 255, 120) if any(k in status_text for k in ["TRIGGERED", "READY", "XAC NHAN", "SAN SANG"]) else (255, 200, 50)
    cv2.putText(frame, "TRANG THAI:", (card_margin + 15, card_margin + 67),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (170, 180, 195), 1, cv2.LINE_AA)
    cv2.putText(frame, status_text, (card_margin + 135, card_margin + 68),
                cv2.FONT_HERSHEY_SIMPLEX, font_sub, status_color, 2, cv2.LINE_AA)

    # Hàng 3: Thanh đo độ tin cậy (Confidence Bar) & Phần trăm
    bar_x = card_margin + 15
    bar_y = card_margin + 88
    max_bar_w = max(100, morse_box_x - bar_x - 170)
    bar_w = min(170, max_bar_w)
    bar_h = 13

    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (45, 50, 60), -1)
    fill_w = int(bar_w * min(max(confidence, 0.0), 1.0))
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), gesture_color, -1)

    # Vạch đánh dấu ngưỡng Threshold
    thresh_x = int(bar_x + bar_w * min(max(threshold, 0.0), 1.0))
    cv2.line(frame, (thresh_x, bar_y - 2), (thresh_x, bar_y + bar_h + 2), (0, 255, 255), 2)

    cv2.putText(frame, f"{confidence * 100:.0f}% (Nguong: {threshold*100:.0f}%)",
                (bar_x + bar_w + 12, bar_y + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 210, 225), 1, cv2.LINE_AA)

    # ----- CỘT PHẢI: HỘP MORSE BUFFER -----
    cv2.rectangle(frame, (morse_box_x, morse_box_y),
                  (morse_box_x + morse_box_w, morse_box_y + morse_box_h), (32, 38, 50), -1)
    cv2.rectangle(frame, (morse_box_x, morse_box_y),
                  (morse_box_x + morse_box_w, morse_box_y + morse_box_h), (0, 220, 255), 1)

    # Tiêu đề hộp
    cv2.putText(frame, "MORSE BUFFER", (morse_box_x + 12, morse_box_y + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 200, 220), 1, cv2.LINE_AA)

    # Chuỗi Morse hiện tại
    buffer_display = morse_buffer if morse_buffer else "(Rong)"
    buffer_color = (0, 255, 255) if morse_buffer else (120, 130, 140)
    cv2.putText(frame, f"[ {buffer_display} ]", (morse_box_x + 12, morse_box_y + 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, buffer_color, 2, cv2.LINE_AA)

    # Xem trước ký tự sắp dịch
    if preview_char:
        cv2.putText(frame, f"DICH: '{preview_char}'", (morse_box_x + 12, morse_box_y + 88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (50, 255, 120), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "DICH: ...", (morse_box_x + 12, morse_box_y + 88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 130, 140), 1, cv2.LINE_AA)

    # ================= BỐ CỤC BOTTOM CARD =================
    bottom_y = h - bottom_bar_height - card_margin

    # Hàng 1: Văn bản đã giải mã
    cv2.putText(frame, "DECODED TEXT:", (card_margin + 15, bottom_y + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 215, 0), 1, cv2.LINE_AA)

    max_chars = max(16, int((w - 240) / 16))
    text_display = decoded_text if decoded_text else "..."
    if len(text_display) > max_chars:
        text_display = "..." + text_display[-max_chars:]
    cv2.putText(frame, text_display + "_", (card_margin + 175, bottom_y + 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

    # Hàng 2: Quy luật cử chỉ
    rule_str = ("QUY LUAT: Cham ngon tro = [ . ]  |  Chum ngon giua = [ _ ]  |  Xoe ban tay = [ Xac nhan ]"
                if w >= 900 else
                "QUY LUAT: Tro = [ . ]  |  Giua = [ _ ]  |  Xoe tay = [ Xac nhan ]")
    cv2.putText(frame, rule_str, (card_margin + 15, bottom_y + 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 200), 1, cv2.LINE_AA)

    # Hàng 3: Phím tắt điều khiển
    hotkey_str = ("[SPACE] Khoang trang | [C] Xoa het | [B] Xoa 1 ky tu | [+] / [-] Nguong | [Q] Thoat"
                  if w >= 900 else
                  "[SPACE] Cach | [C] Xoa | [B] Backspace | [+/-] Nguong | [Q] Thoat")
    cv2.putText(frame, hotkey_str, (card_margin + 15, bottom_y + 92),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 175, 190), 1, cv2.LINE_AA)

    # Hiệu ứng viền chớp sáng nếu vừa ghi nhận
    if flash_active:
        cv2.rectangle(frame, (0, 0), (w, h), (0, 255, 120), 8)

    return frame
