"""
Ứng dụng nhận diện mã Morse qua cử chỉ bàn tay thời gian thực (Real-time App).
Tích hợp MediaPipe Hands, mô hình PyTorch Bi-LSTM, bộ máy trạng thái xác nhận cử chỉ
(Gesture Confirmation State Machine) và giao diện HUD hiển thị trực quan trên OpenCV.
"""

import io
import os
import sys
import threading
import cv2
import numpy as np
import torch

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Thư viện âm thanh trên Windows
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

from config import (
    ACTIONS,
    IDX_TO_LABEL,
    MODEL_PATH,
    SEQUENCE_LENGTH,
    INPUT_SIZE,
    CONFIDENCE_THRESHOLD,
    COOLDOWN_FRAMES,
    CAMERA_INDEX,
    DEVICE
)
from utils import (
    create_hand_detector,
    extract_landmarks,
    normalize_landmarks,
    draw_styled_landmarks,
    draw_hud,
    detect_hand_gesture_rules
)
from model import BiLSTMClassifier, load_checkpoint
from morse_code import decode_morse_symbol


def play_beep(freq: int, duration_ms: int):
    """Phát âm thanh chuẩn mã Morse không làm block luồng camera (Non-blocking)."""
    if HAS_WINSOUND:
        try:
            threading.Thread(target=winsound.Beep, args=(freq, duration_ms), daemon=True).start()
        except Exception:
            pass


def run_realtime_morse_recognition():
    # 1. Kiểm tra file trọng số mô hình
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Không tìm thấy file trọng số mô hình tại: {MODEL_PATH}")
        print("[GỢI Ý] Bạn cần thu thập dữ liệu (python collect_data.py) và huấn luyện (python train.py) trước!")
        return

    # 2. Khởi tạo và tải mô hình PyTorch Bi-LSTM
    print(f"[INFO] Đang khởi động mô hình trên thiết bị: {DEVICE}...")
    model = BiLSTMClassifier().to(DEVICE)
    model = load_checkpoint(model, MODEL_PATH, device=DEVICE)
    model.eval()

    # 3. Mở webcam và MediaPipe
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Không thể mở webcam index {CAMERA_INDEX}. Vui lòng kiểm tra thiết bị!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hand_detector = create_hand_detector()

    # Bộ đệm chuỗi khung hình cho mô hình Bi-LSTM (Sliding Window)
    sequence_buffer = []

    # Trạng thái văn bản và mã Morse
    morse_buffer = ""
    decoded_text = ""

    # =========================================================================
    # BỘ MÁY TRẠNG THÁI XÁC NHẬN CỬ CHỈ (GESTURE CONFIRMATION STATE MACHINE)
    # =========================================================================
    current_threshold = CONFIDENCE_THRESHOLD
    active_candidate = "idle"
    hold_counter = 0
    HOLD_REQUIRED = 4            # Cần giữ cử chỉ ổn định trong 4 frame (~0.13s)
    is_gesture_triggered = False  # Đánh dấu đã ghi nhận cử chỉ hiện tại
    cooldown = 0
    flash_frames = 0
    idle_counter = 0

    print("\n" + "="*65)
    print("   HỆ THỐNG NHẬN DIỆN MÃ MORSE QUA CỬ CHỈ BÀN TAY (BI-LSTM)")
    print("="*65)
    print("Quy ước cử chỉ:")
    print(" - DOT    ('.'): Chạm ngón trỏ và ngón cái (Pinch)")
    print(" - DASH   ('_'): Chụm ngón cái và ngón giữa")
    print(" - COMMIT:      Xòe bàn tay (Open Hand) -> Dịch chuỗi Morse thành ký tự (Xác nhận)")
    print(" - IDLE:        Bàn tay thả lỏng / Trạng thái nghỉ -> Chờ cử chỉ tiếp theo")
    print("\nPhím tắt điều khiển:")
    print(" [SPACE]: Thêm khoảng trắng phân tách từ")
    print(" [C]    : Xóa toàn bộ văn bản và bộ đệm (Clear All)")
    print(" [B]    : Xóa 1 ký tự gần nhất (Backspace)")
    print(" [+] / [-]: Tăng / Giảm ngưỡng xác suất nhận diện")
    print(" [Q] hoặc [ESC]: Thoát ứng dụng")
    print("="*65 + "\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Lật ảnh ngang như gương soi (Mirror view)
        frame = cv2.flip(frame, 1)

        # Chuyển đổi màu và nhận diện bàn tay
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hand_detector.process(rgb_frame)

        current_hand = None
        multi_hand_landmarks = getattr(results, "multi_hand_landmarks", None)
        if multi_hand_landmarks:
            current_hand = multi_hand_landmarks[0]
            draw_styled_landmarks(frame, current_hand)

        # Trích xuất và chuẩn hóa đặc trưng (63 chiều)
        raw_landmarks = extract_landmarks(current_hand)
        normalized_features = normalize_landmarks(raw_landmarks)

        # Cập nhật cửa sổ trượt (Sliding Window 30 frame)
        sequence_buffer.append(normalized_features)
        if len(sequence_buffer) > SEQUENCE_LENGTH:
            sequence_buffer.pop(0)

        # 1. Nhận diện hình học giải phẫu trực tiếp từ Hand Landmarks (Rule-based)
        rule_class, rule_conf = detect_hand_gesture_rules(current_hand)

        # 2. Dự đoán bằng mô hình Bi-LSTM nếu đã tích lũy đủ 30 khung hình
        model_class = "idle"
        model_conf = 0.0
        if len(sequence_buffer) == SEQUENCE_LENGTH and current_hand is not None:
            input_tensor = torch.tensor(
                np.array([sequence_buffer]), dtype=torch.float32
            ).to(DEVICE)  # shape: (1, 30, 63)

            with torch.no_grad():
                logits = model(input_tensor)
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred_idx = int(np.argmax(probabilities))
                model_class = IDX_TO_LABEL[pred_idx]
                model_conf = float(probabilities[pred_idx])

        # 3. KẾT HỢP AN TOÀN TUYỆT ĐỐI (KHẮC PHỤC TRIỆT ĐỂ LỖI XÒE TAY TỰ NHẬN THÀNH DOT):
        # - Xòe bàn tay: rule_class == 'commit' -> Tuyệt đối không bao giờ nhận diện thành dot/dash!
        # - Chạm ngón trỏ và ngón cái: rule_class == 'dot'
        # - Chụm ngón cái và ngón giữa: rule_class == 'dash'
        # - Thả lỏng / Không thao tác ngón: rule_class == 'idle'
        if current_hand is None:
            predicted_class = "idle"
            confidence = 0.0
        elif rule_class in ["dot", "dash", "commit"]:
            predicted_class = rule_class
            confidence = max(rule_conf, model_conf if model_class == rule_class else 0.0)
        else:
            predicted_class = "idle"
            confidence = 0.0

        # Giảm bộ đếm cooldown và flash
        if cooldown > 0:
            cooldown -= 1
        if flash_frames > 0:
            flash_frames -= 1

        # =====================================================================
        # LOGIC XÁC NHẬN VÀ GHI NHẬN VÀO MORSE BUFFER
        # =====================================================================
        status_msg = "CHO CU CHI (READY)"

        # Kiểm tra điều kiện cử chỉ hợp lệ (dot, dash, commit)
        if predicted_class != "idle" and confidence >= current_threshold:
            idle_counter = 0

            if predicted_class == active_candidate:
                hold_counter += 1
            else:
                active_candidate = predicted_class
                hold_counter = 1
                is_gesture_triggered = False

            if is_gesture_triggered:
                status_msg = f"DA GHI [{active_candidate.upper()}] (Tha long tay de tiep)"
            elif cooldown > 0:
                status_msg = f"COOLDOWN ({cooldown})"
            else:
                status_msg = f"GIU YEN ({hold_counter}/{HOLD_REQUIRED})"

            # KÍCH HOẠT HÀNH ĐỘNG KHI GIỮ ĐỦ SỐ KHUNG HÌNH (HOLD_REQUIRED)
            if hold_counter >= HOLD_REQUIRED and not is_gesture_triggered and cooldown == 0:
                if active_candidate == "dot":
                    morse_buffer += "."
                    play_beep(850, 90)  # Bíp ngắn
                    flash_frames = 4
                    print(f"[ACTION] Nhận diện DOT '.' | Morse Buffer: [ {morse_buffer} ]")
                    is_gesture_triggered = True
                    cooldown = COOLDOWN_FRAMES
                    status_msg = "TRIGGERED [DOT .]"

                elif active_candidate == "dash":
                    morse_buffer += "-"
                    play_beep(850, 240) # Bíp dài
                    flash_frames = 4
                    print(f"[ACTION] Nhận diện DASH '_' | Morse Buffer: [ {morse_buffer} ]")
                    is_gesture_triggered = True
                    cooldown = COOLDOWN_FRAMES
                    status_msg = "TRIGGERED [DASH _]"

                elif active_candidate == "commit":
                    # Xòe bàn tay: Dịch chuỗi Morse hiện tại thành chữ cái (Xác nhận)
                    if morse_buffer:
                        char = decode_morse_symbol(morse_buffer)
                        decoded_text += char
                        play_beep(1300, 150)
                        flash_frames = 6
                        print(f"[ACTION] XÒE BÀN TAY (XÁC NHẬN) chuỗi '{morse_buffer}' -> Ký tự: '{char}' | Văn bản: '{decoded_text}'")
                        morse_buffer = ""
                        is_gesture_triggered = True
                        cooldown = COOLDOWN_FRAMES
                        status_msg = f"XAC NHAN -> '{char}'"
                    else:
                        # Nếu bộ đệm đang trống, xòe bàn tay là trạng thái sẵn sàng
                        status_msg = "XOE TAY (SAN SANG)"

        else:
            # Khi người dùng thả lỏng tay (IDLE) hoặc rút tay khỏi camera
            hold_counter = 0
            idle_counter += 1

            # Sau 2 khung hình ở trạng thái thả lỏng, giải phóng chốt để cử chỉ tiếp theo được kích hoạt
            if idle_counter >= 2:
                active_candidate = "idle"
                is_gesture_triggered = False

            if cooldown > 0:
                status_msg = f"COOLDOWN ({cooldown})"
            else:
                status_msg = "CHO CU CHI (READY)"

        # Ký tự xem trước nếu đang có chuỗi trong morse_buffer
        preview_char = decode_morse_symbol(morse_buffer) if morse_buffer else ""

        # Vẽ giao diện HUD hiện đại
        frame = draw_hud(
            frame=frame,
            predicted_class=predicted_class,
            confidence=confidence,
            threshold=current_threshold,
            morse_buffer=morse_buffer,
            preview_char=preview_char,
            decoded_text=decoded_text,
            status_text=status_msg,
            flash_active=(flash_frames > 0)
        )

        cv2.imshow("Nhan dien ma Morse qua cu chi (MediaPipe + Bi-LSTM)", frame)

        # Xử lý các phím tắt
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q') or key == 27:  # Q hoặc ESC để thoát
            break
        elif key == 32:  # Phím Spacebar trên bàn phím: Thêm khoảng trắng phân tách từ
            if morse_buffer:
                char = decode_morse_symbol(morse_buffer)
                decoded_text += char
                morse_buffer = ""
            decoded_text += " "
            play_beep(600, 100)
            flash_frames = 4
            print(f"[KEYBOARD SPACE] Thêm khoảng trắng -> Văn bản: '{decoded_text}'")
        elif key == ord('c') or key == ord('C'):  # C: Xóa toàn bộ
            morse_buffer = ""
            decoded_text = ""
            print("[RESET] Đã xóa toàn bộ văn bản và bộ đệm Morse!")
        elif key == ord('b') or key == ord('B'):  # B: Xóa 1 ký tự gần nhất (Backspace)
            if morse_buffer:
                morse_buffer = morse_buffer[:-1]
                print(f"[BACKSPACE] Bộ đệm Morse: [ {morse_buffer} ]")
            elif decoded_text:
                decoded_text = decoded_text[:-1]
                print(f"[BACKSPACE] Văn bản đã dịch: '{decoded_text}'")
        elif key == ord('+') or key == ord('='):  # Tăng ngưỡng
            current_threshold = min(0.95, current_threshold + 0.05)
            print(f"[CONFIG] Đã tăng ngưỡng xác suất lên: {current_threshold:.2f}")
        elif key == ord('-') or key == ord('_'):  # Giảm ngưỡng
            current_threshold = max(0.40, current_threshold - 0.05)
            print(f"[CONFIG] Đã giảm ngưỡng xác suất xuống: {current_threshold:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    hand_detector.close()
    print("[INFO] Ứng dụng đã kết thúc an toàn.")


if __name__ == "__main__":
    run_realtime_morse_recognition()
