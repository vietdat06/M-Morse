"""
Script thu thập tập dữ liệu cử chỉ bàn tay qua Webcam cho mô hình Bi-LSTM.
CHẾ ĐỘ THỦ CÔNG: Chỉ bắt đầu ghi dữ liệu khi người dùng chủ động nhấn phím [SPACE].
"""

import io
import os
import sys
import time
import cv2
import numpy as np

# Đảm bảo in tiếng Việt trên console không bị lỗi encoding
if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from config import (
    ACTIONS,
    DATA_DIR,
    SEQUENCE_LENGTH,
    NUM_SEQUENCES,
    CAMERA_INDEX
)
from utils import (
    create_hand_detector,
    extract_landmarks,
    normalize_landmarks,
    draw_styled_landmarks
)

# Hướng dẫn thao tác từng cử chỉ chuẩn:
GESTURE_DESCRIPTIONS = {
    'dot': 'Cham ngon tro va ngon cai -> Dau "."',
    'dash': 'Chum ngon cai va ngon giua -> Dau "_"',
    'commit': 'Xoe ban tay (5 ngon mo rong) -> Xac nhan ky tu',
    'idle': 'Ban tay tha long / nghi -> Trang thai cho'
}


def prepare_directories():
    """Tạo thư mục cho từng lớp cử chỉ nếu chưa tồn tại."""
    for action in ACTIONS:
        action_path = os.path.join(DATA_DIR, action)
        os.makedirs(action_path, exist_ok=True)


def get_existing_sequence_count(action: str) -> int:
    """Đếm số file mẫu đã có trong thư mục của action."""
    action_path = os.path.join(DATA_DIR, action)
    if not os.path.exists(action_path):
        return 0
    files = [f for f in os.listdir(action_path) if f.endswith(".npy")]
    return len(files)


def collect_gesture_data():
    prepare_directories()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Không thể mở webcam index {CAMERA_INDEX}. Vui lòng kiểm tra lại camera!")
        return

    # Cấu hình độ phân giải camera
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    hand_detector = create_hand_detector()

    print("\n" + "="*65)
    print("   CÔNG CỤ THU THẬP DỮ LIỆU CỬ CHỈ (ĐIỀU KHIỂN BẰNG PHÍM SPACE)")
    print("="*65)
    print("Hướng dẫn điều khiển:")
    print("  👉 Nhấn [SPACE] : Bắt đầu đếm ngược và ghi 1 mẫu cử chỉ (30 frame)")
    print("  👉 Nhấn [N]     : Bỏ qua và chuyển sang cử chỉ tiếp theo")
    print("  👉 Nhấn [Q]     : Thoát chương trình")
    print("="*65 + "\n")

    for action_idx, action in enumerate(ACTIONS):
        existing_count = get_existing_sequence_count(action)
        samples_collected_this_session = 0
        target_session_samples = NUM_SEQUENCES

        print(f"\n--> [LỚP {action_idx + 1}/{len(ACTIONS)}]: CỬ CHỈ '{action.upper()}'")
        print(f"    Thao tác: {GESTURE_DESCRIPTIONS.get(action, '')}")
        print(f"    Số mẫu hiện có sẵn trong máy: {existing_count}")
        print(f"    Mục tiêu thu thập phiên này: {target_session_samples} mẫu")

        skip_to_next_action = False

        while samples_collected_this_session < target_session_samples:
            # ==================================================================
            # TRẠNG THÁI 1: CHỜ NGƯỜI DÙNG NHẤN PHÍM SPACE (WAITING FOR SPACE)
            # Hệ thống KHÔNG TỰ ĐỘNG GHI dữ liệu, người dùng có toàn quyền chuẩn bị
            # ==================================================================
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape

                # Chạy nhận diện bàn tay xem trước để người dùng căn chỉnh góc tay
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hand_detector.process(rgb_frame)

                hand_detected = False
                multi_hand_landmarks = getattr(results, "multi_hand_landmarks", None)
                if multi_hand_landmarks:
                    hand_detected = True
                    for hlms in multi_hand_landmarks:
                        draw_styled_landmarks(frame, hlms)

                # Vẽ thẻ giao diện hướng dẫn chờ bấm SPACE
                overlay = frame.copy()
                card_h = 175
                cv2.rectangle(overlay, (20, 20), (w - 20, card_h), (25, 30, 38), -1)
                frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
                cv2.rectangle(frame, (20, 20), (w - 20, card_h), (0, 200, 255), 2)

                # Dòng 1: Tên cử chỉ
                cv2.putText(frame, f"CU CHI: [{action.upper()}] - {GESTURE_DESCRIPTIONS.get(action, '')}",
                            (40, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

                # Dòng 2: Tiến độ mẫu
                prog_str = f"Tien do: {samples_collected_this_session + 1}/{target_session_samples} | Tong da luu: {existing_count + samples_collected_this_session}"
                cv2.putText(frame, prog_str, (40, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 200, 210), 1, cv2.LINE_AA)

                # Dòng 3: Trạng thái phát hiện tay
                if hand_detected:
                    status_text = "[OK] Da thay ban tay trong khung hinh"
                    status_color = (50, 255, 100)
                else:
                    status_text = "[CHUYEN TAY] Hay dua ban tay vao truoc camera"
                    status_color = (0, 165, 255)
                cv2.putText(frame, status_text, (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 1, cv2.LINE_AA)

                # Dòng 4: Chỉ dẫn phím bấm to rõ
                cv2.putText(frame, ">>> NHAN PHIM [SPACE] DE GHI MAU NAY | [N] Chuyen lop | [Q] Thoat <<<",
                            (40, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

                cv2.imshow("Thu thap du lieu MediaPipe - BiLSTM", frame)

                key = cv2.waitKey(20) & 0xFF
                if key == 32:  # Mã phím SPACE
                    # Người dùng bấm SPACE -> Bắt đầu quá trình ghi mẫu này
                    break
                elif key == ord('n') or key == ord('N'):
                    print(f"[INFO] Bỏ qua lớp '{action}', chuyển sang lớp tiếp theo.")
                    skip_to_next_action = True
                    break
                elif key == ord('q') or key == ord('Q') or key == 27:
                    print("[INFO] Đã thoát thu thập dữ liệu.")
                    cap.release()
                    cv2.destroyAllWindows()
                    hand_detector.close()
                    return

            if skip_to_next_action:
                break

            # ==================================================================
            # TRẠNG THÁI 2: ĐẾM NGƯỢC 1.5 GIÂY (Để người dùng ổn định tư thế)
            # ==================================================================
            countdown_duration = 1.5
            start_countdown = time.time()

            while time.time() - start_countdown < countdown_duration:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hand_detector.process(rgb_frame)
                multi_hand_landmarks = getattr(results, "multi_hand_landmarks", None)
                if multi_hand_landmarks:
                    for hlms in multi_hand_landmarks:
                        draw_styled_landmarks(frame, hlms)

                time_left = max(0.0, countdown_duration - (time.time() - start_countdown))

                overlay = frame.copy()
                cv2.rectangle(overlay, (50, 50), (w - 50, 180), (20, 20, 40), -1)
                frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
                cv2.rectangle(frame, (50, 50), (w - 50, 180), (0, 165, 255), 2)

                cv2.putText(frame, f"CHUAN BI GIU YEN CU CHI: [{action.upper()}]",
                            (70, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"BAT DAU GHI SAU: {time_left:.1f} giay...",
                            (70, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2, cv2.LINE_AA)

                cv2.imshow("Thu thap du lieu MediaPipe - BiLSTM", frame)
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    hand_detector.close()
                    return

            # ==================================================================
            # TRẠNG THÁI 3: GHI ĐỦ SEQUENCE_LENGTH (30) KHUNG HÌNH LIÊN TIẾP
            # ==================================================================
            sequence_landmarks = []
            frame_num = 0
            last_frame = None

            while frame_num < SEQUENCE_LENGTH:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hand_detector.process(rgb_frame)

                current_hand = None
                multi_hand_landmarks = getattr(results, "multi_hand_landmarks", None)
                if multi_hand_landmarks:
                    current_hand = multi_hand_landmarks[0]
                    draw_styled_landmarks(frame, current_hand)

                # Trích xuất và chuẩn hóa tọa độ đặc trưng (63 chiều)
                raw_lms = extract_landmarks(current_hand)
                norm_lms = normalize_landmarks(raw_lms)
                sequence_landmarks.append(norm_lms)
                frame_num += 1

                # Hiển thị trạng thái đang ghi màu xanh lá nổi bật
                overlay = frame.copy()
                cv2.rectangle(overlay, (50, 50), (w - 50, 170), (15, 45, 20), -1)
                frame = cv2.addWeighted(overlay, 0.88, frame, 0.12, 0)
                cv2.rectangle(frame, (50, 50), (w - 50, 170), (0, 255, 100), 2)

                cv2.putText(frame, f"*** DANG GHI AM CỬ CHỈ: [{action.upper()}] ***",
                            (70, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 100), 2, cv2.LINE_AA)
                cv2.putText(frame, f"Mau {samples_collected_this_session + 1}/{target_session_samples} | Khung hinh: {frame_num}/{SEQUENCE_LENGTH}",
                            (70, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

                # Thanh tiến trình ghi
                bar_w = int((w - 140) * (frame_num / SEQUENCE_LENGTH))
                cv2.rectangle(frame, (70, 150), (70 + bar_w, 158), (0, 255, 100), -1)

                cv2.imshow("Thu thap du lieu MediaPipe - BiLSTM", frame)
                last_frame = frame
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    hand_detector.close()
                    return

            if not sequence_landmarks:
                print("[ERROR] Không đọc được khung hình nào từ camera, dừng thu thập mẫu này.")
                break

            # ==================================================================
            # TRẠNG THÁI 4: LƯU SEQUENCE VÀO FILE .NPY VÀ THÔNG BÁO HOÀN TẤT MẪU
            # ==================================================================
            sequence_arr = np.array(sequence_landmarks, dtype=np.float32)
            total_current_files = get_existing_sequence_count(action)
            save_file = os.path.join(DATA_DIR, action, f"sample_{total_current_files:04d}.npy")
            np.save(save_file, sequence_arr)

            samples_collected_this_session += 1
            print(f"  [SUCCESS] Đã ghi thành công mẫu {samples_collected_this_session}/{target_session_samples} cho [{action}] -> {os.path.basename(save_file)}")

            # Hiển thị thông báo đã lưu 0.4s
            if last_frame is not None:
                _, last_w, _ = last_frame.shape
                overlay = last_frame.copy()
                cv2.rectangle(overlay, (50, 50), (last_w - 50, 150), (10, 60, 30), -1)
                saved_frame = cv2.addWeighted(overlay, 0.9, last_frame, 0.1, 0)
                cv2.putText(saved_frame, f"DA LUU THANH CONG MAU {samples_collected_this_session}! Chuan bi mau tiep theo...",
                            (70, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (50, 255, 150), 2, cv2.LINE_AA)
                cv2.imshow("Thu thap du lieu MediaPipe - BiLSTM", saved_frame)
                cv2.waitKey(400)

    print("\n" + "="*65)
    print("[HOÀN TẤT] Quá trình thu thập dữ liệu đã hoàn thành!")
    print(f"Toàn bộ dữ liệu được lưu tại thư mục: {DATA_DIR}")
    print("="*65 + "\n")

    cap.release()
    cv2.destroyAllWindows()
    hand_detector.close()


if __name__ == "__main__":
    collect_gesture_data()
