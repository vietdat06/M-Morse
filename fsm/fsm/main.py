"""
main.py
Chuong trinh chinh: Giai ma ma Morse qua cu chi ban tay bang MediaPipe + FSM.
Chay tren webcam truc tiep voi giao dien HUD OpenCV truc quan.
"""

import sys
import time
import cv2
from detector import HandDetector
from morse_fsm import MorseFSM
from ui_renderer import UIRenderer


def main():
    print("=" * 60)
    print("  HE THONG GIAI MA MA MORSE QUA CU CHI BAN TAY (MediaPipe + FSM)")
    print("=" * 60)
    print("[Huong dan nhanh]")
    print("  - Chum ngon Cai + ngon Tro   : Dau Cham (.)")
    print("  - Chum ngon Cai + ngon Giua  : Dau Gach (-)")
    print("  - Nam chat tay (Fist)        : Xoa (Backspace)")
    print("  - Mo ban tay > 1.0 giay      : Tu dong chot ky tu")
    print("  - Mo ban tay > 2.5 giay      : Tu dong chen dau cach")
    print("  - Phim 'C'                   : Xoa toan bo van ban")
    print("  - Phim 'H'                   : An / Hien bang huong dan")
    print("  - Phim 'ESC' hoac 'Q'        : Thoat chuong trinh")
    print("=" * 60)

    # Khoi tao Camera
    camera_index = 0
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"[LOI] Khong the mo Webcam tai index {camera_index}!")
        print("Vui long kiem tra camera cua may tinh hoac thu doi chi so camera khac.")
        return

    # Thiet lap do phan giai camera (720p de ro net va muot)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Khoi tao cac module
    detector = HandDetector(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
        pinch_threshold_ratio=0.32,
        debounce_frames=3,
    )
    fsm = MorseFSM(letter_timeout=1.0, word_timeout=2.5)
    ui = UIRenderer()

    window_name = "Morse Hand Decoder (MediaPipe + FSM)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    prev_time = time.time()
    fps = 30.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[Canh bao] Khong nhan duoc khung hinh tu Webcam.")
                time.sleep(0.05)
                continue

            # Lat nguoc anh theo chieu ngang (Mirror) de cu chi tu nhien nhu soi guong
            frame = cv2.flip(frame, 1)

            # Tinh toan FPS thoi gian thuc
            curr_time = time.time()
            dt = curr_time - prev_time
            prev_time = curr_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            # Chuyen sang RGB de MediaPipe xu ly
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 1. Nhan dien ban tay & cu chi
            stable_gesture, landmarks, _ = detector.process(frame_rgb)

            # 2. Cap nhat may trang thai FSM
            fsm.update(stable_gesture)

            # 3. Ve khung xuong ban tay
            if landmarks:
                detector.draw_landmarks(frame, landmarks)

            # 4. Ve giao dien HUD truc quan
            frame = ui.render(frame, fsm, stable_gesture, fps)

            # 5. Hien thi khung hinh
            cv2.imshow(window_name, frame)

            # Xu ly phim bam
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):  # ESC hoac Q de thoat
                print("\n[Thong bao] Nguoi dung yeu cau thoat chuong trinh.")
                break
            elif key in (ord("c"), ord("C")):     # C de xoa toan bo
                fsm.clear_all()
            elif key in (ord("h"), ord("H")):     # H de an/hien huong dan
                ui.toggle_cheatsheet()

    except KeyboardInterrupt:
        print("\n[Thong bao] Ngat chuong trinh bang KeyboardInterrupt.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[Thong bao] Da giai phong Webcam va dong cua so thanh cong.")


if __name__ == "__main__":
    main()
