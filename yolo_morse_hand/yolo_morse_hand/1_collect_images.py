import cv2
import os
import time
from config import RAW_IMAGES_DIR, CLASSES

def main():
    # Tạo cấu trúc thư mục lưu trữ cho từng class
    for cls in CLASSES:
        cls_folder = os.path.join(RAW_IMAGES_DIR, cls)
        os.makedirs(cls_folder, exist_ok=True)

    # Khởi động Webcam (thường index là 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[LỖI] Không thể mở Webcam. Vui lòng kiểm tra lại camera của bạn!")
        return

    # Thiết lập độ phân giải chuẩn
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    current_class_idx = 0
    is_auto_capture = False
    last_capture_time = 0
    capture_interval = 0.25  # Chụp mỗi 0.25s khi ở chế độ liên tục

    print("\n" + "="*60)
    print(" HỆ THỐNG THU THẬP DỮ LIỆU CỬ CHỈ TAY CHO YOLO MORSE (3 CỬ CHỈ)")
    print("="*60)
    print(f" - Nhấn phím 1 -> {len(CLASSES)}: Đổi loại cử chỉ cần chụp")
    print(" - Nhấn SPACE      : Chụp 1 tấm ảnh")
    print(" - Nhấn 'c'        : Bật / Tắt chế độ tự chụp liên tục")
    print(" - Nhấn 'q'        : Lưu và Thoát")
    print("="*60 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[CẢNH BÁO] Không nhận được khung hình từ webcam.")
            break

        # Lật ảnh theo chiều ngang (Mirror) để thao tác tự nhiên hơn
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        current_class = CLASSES[current_class_idx]
        cls_folder = os.path.join(RAW_IMAGES_DIR, current_class)
        existing_count = len([f for f in os.listdir(cls_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])

        # Vẽ giao diện Overlay thông tin trực quan
        # Thanh header tối màu phía trên
        cv2.rectangle(frame, (0, 0), (w, 90), (20, 20, 20), -1)
        
        # Tiêu đề lớp hiện tại
        class_text = f"CỬ CHỈ [{current_class_idx + 1}/{len(CLASSES)}]: {current_class.upper()}"
        cv2.putText(frame, class_text, (20, 35), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 255, 255), 2)
        
        count_text = f"Đã chụp: {existing_count} ảnh (Khuyên dùng: 40-60 ảnh/lớp)"
        cv2.putText(frame, count_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

        # Trạng thái Auto capture
        if is_auto_capture:
            status_text = "AUTO BURST: DANG CHUP..."
            cv2.rectangle(frame, (w - 320, 15), (w - 20, 65), (0, 0, 180), -1)
            cv2.putText(frame, status_text, (w - 305, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            status_text = "CHUP DON: Nhan SPACE"
            cv2.rectangle(frame, (w - 320, 15), (w - 20, 65), (50, 50, 50), -1)
            cv2.putText(frame, status_text, (w - 305, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

        # Khung hướng dẫn phím ở đáy màn hình
        cv2.rectangle(frame, (0, h - 40), (w, h), (15, 15, 15), -1)
        help_text = f"[1-{len(CLASSES)}] Doi cu chi | [SPACE] Chup 1 anh | [C] Tu chup lien tuc | [Q] Thoat"
        cv2.putText(frame, help_text, (20, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 220, 180), 1)

        # Khung vuông tham chiếu để người dùng giơ tay vào giữa
        box_size = min(h, w) // 2
        cx, cy = w // 2, h // 2
        top_left = (cx - box_size // 2, cy - box_size // 2)
        bottom_right = (cx + box_size // 2, cy + box_size // 2)
        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
        cv2.putText(frame, "Dat tay vao khu vuc nay", (top_left[0], top_left[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        # Xử lý chụp tự động nếu đang bật Burst mode
        current_time = time.time()
        do_capture = False
        if is_auto_capture and (current_time - last_capture_time >= capture_interval):
            do_capture = True

        cv2.imshow("Thu thap anh cu chi - YOLO Morse", frame)
        key = cv2.waitKey(1) & 0xFF

        # Xử lý phím bấm
        if key == ord('q') or key == 27:  # Q hoặc ESC
            break
        elif ord('1') <= key < ord('1') + len(CLASSES):
            current_class_idx = key - ord('1')
            print(f"[*] Chuyển sang cử chỉ: {CLASSES[current_class_idx]}")
        elif key == 32:  # Phím SPACE
            do_capture = True
        elif key == ord('c') or key == ord('C'):
            is_auto_capture = not is_auto_capture
            state_str = "BẬT" if is_auto_capture else "TẮT"
            print(f"[*] Chế độ chụp liên tục: {state_str}")

        if do_capture:
            # Lưu ảnh gốc (không có các chữ overlay vẽ đè)
            raw_save = cv2.flip(cap.read()[1], 1) if ret else frame
            timestamp = int(time.time() * 1000)
            filename = f"{current_class}_{timestamp}.jpg"
            save_path = os.path.join(cls_folder, filename)
            cv2.imwrite(save_path, raw_save)
            last_capture_time = current_time
            print(f"[+] Đã lưu: {save_path}")

    cap.release()
    cv2.destroyAllWindows()
    print("\n[THÀNH CÔNG] Đã hoàn tất phiên thu thập ảnh!")

if __name__ == "__main__":
    main()
