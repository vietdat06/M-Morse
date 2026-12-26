import cv2
import os
import sys
import numpy as np
from ultralytics import YOLO

from config import (
    DEFAULT_MODEL_PATH,
    CLASSES,
    CONFIDENCE_THRESHOLD,
    GESTURE_TO_ACTION
)
from morse_engine import MorseEngine

def draw_hud(frame, morse_engine, active_gesture, progress, is_simulated=False):
    """Vẽ giao diện điều khiển (HUD) chuyên nghiệp trên khung hình"""
    h, w, _ = frame.shape

    # 1. Bảng điều khiển chính ở nửa dưới màn hình (Overlay tối mờ)
    hud_h = 175
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - hud_h), (w, h), (18, 18, 24), -1)
    # Độ trong suốt alpha = 0.85
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Viền trên của HUD
    cv2.line(frame, (0, h - hud_h), (w, h - hud_h), (0, 220, 255), 2)

    # 2. Hiển thị thông báo trạng thái hoặc chế độ mô phỏng nếu có
    if is_simulated:
        mode_text = "[CHẾ ĐỘ MÔ PHỎNG - BẤM PHÍM 1..5 ĐỂ TEST KHI CHƯA TRAIN MODEL]"
        cv2.putText(frame, mode_text, (20, h - hud_h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 1)
    else:
        status_text = f"Trạng thái: {morse_engine.last_action_desc}"
        cv2.putText(frame, status_text, (20, h - hud_h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # 3. Chuỗi mã Morse đang nhập và ký tự xem trước
    morse_buffer = morse_engine.morse_buffer
    preview_char = morse_engine.get_preview_char()
    
    buffer_display = f"Mã Morse:  {morse_buffer if morse_buffer else '(Trống)'}"
    cv2.putText(frame, buffer_display, (20, h - hud_h + 65), cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 255, 255), 2)

    if preview_char:
        preview_text = f"-> [ {preview_char} ]"
        cv2.putText(frame, preview_text, (380, h - hud_h + 65), cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 255, 100), 2)

    # 4. Văn bản hoàn chỉnh đã giải mã
    decoded = morse_engine.decoded_sentence
    text_display = f"Văn Bản:   {decoded if decoded else '_'}"
    # Đổi màu xanh neon bắt mắt cho câu văn bản
    cv2.putText(frame, text_display, (20, h - hud_h + 115), cv2.FONT_HERSHEY_DUPLEX, 1.0, (50, 255, 50), 2)

    # 5. Thanh tiến trình giữ cử chỉ (Hold Progress Bar)
    bar_x = 20
    bar_y = h - 25
    bar_w = 400
    bar_h = 14
    # Khung nền thanh tiến trình
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    if progress > 0:
        fill_w = int(bar_w * progress)
        fill_color = (0, 255, 255) if progress < 0.99 else (0, 255, 0)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), fill_color, -1)
    
    prog_label = f"Giữ tay: {int(progress * 100)}%"
    cv2.putText(frame, prog_label, (bar_x + bar_w + 15, bar_y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    # 6. Bảng tra cứu cử chỉ nhanh ở góc phải (3 cử chỉ tinh gọn)
    guide_x = w - 300
    cv2.putText(frame, "HUONG DAN CU CHI:", (guide_x, h - hud_h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
    cv2.putText(frame, "- FIST (Nam tay): Dau cham (.)", (guide_x, h - hud_h + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
    cv2.putText(frame, "- PALM (Xoe tay): Dau gach (-)", (guide_x, h - hud_h + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
    cv2.putText(frame, "- OK   (Gio OK) : Hien chu cai", (guide_x, h - hud_h + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 120), 1)
    cv2.putText(frame, "[C] Xoa het | [Q] Thoat", (guide_x, h - hud_h + 150), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 200, 255), 1)

def main():
    print("="*60)
    print(" HỆ THỐNG NHẬN DIỆN CỬ CHỈ BÀN TAY GIẢI MÃ MORSE (YOLO)")
    print("="*60)

    # Kiểm tra đường dẫn mô hình
    model_path = DEFAULT_MODEL_PATH
    if len(sys.argv) > 1:
        model_path = sys.argv[1]

    is_simulated = False
    model = None

    if os.path.exists(model_path):
        print(f"[*] Đang tải mô hình YOLO từ: {model_path}")
        model = YOLO(model_path)
        print("[THÀNH CÔNG] Đã tải mô hình YOLO!")
    else:
        print("\n[CHÚ Ý]")
        print(f"Không tìm thấy file mô hình tại: {model_path}")
        print("-> Bạn chưa chạy huấn luyện mô hình (Script 3_train.py).")
        print("-> Chương trình sẽ tự động bật 'CHẾ ĐỘ MÔ PHỎNG / TEST PHÍM' để bạn")
        print("   có thể trải nghiệm cơ chế giải mã Morse và âm thanh trước!")
        print("   (Bấm phím 1: Fist/Dot, 2: Palm/Dash, 3: OK/Hiện chữ)")
        print("="*60 + "\n")
        is_simulated = True

    # Khởi tạo Morse Engine
    morse_engine = MorseEngine()

    # Mở webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[LỖI] Không thể mở Webcam. Vui lòng kiểm tra lại thiết bị!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    simulated_gesture = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        detected_gesture = None
        best_conf = 0.0
        best_box = None

        # 1. Nhận diện bằng YOLO nếu có mô hình
        if model is not None and not is_simulated:
            results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
            
            if results and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                for box in boxes:
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    
                    if conf > best_conf and cls_id < len(CLASSES):
                        best_conf = conf
                        detected_gesture = CLASSES[cls_id]
                        xyxy = box.xyxy[0].cpu().numpy().astype(int)
                        best_box = xyxy

        # Nếu đang ở chế độ phím bấm mô phỏng
        if is_simulated and simulated_gesture:
            detected_gesture = simulated_gesture

        # 2. Vẽ Bounding Box của Bàn tay nếu tìm thấy
        if best_box is not None and detected_gesture:
            x1, y1, x2, y2 = best_box
            # Khung bàn tay màu xanh lá sáng
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 120), 3)

            # Nhãn hiển thị trên đầu khung
            label = f"{detected_gesture.upper()}: {int(best_conf * 100)}%"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - 30)), (x1 + label_size[0] + 10, y1), (0, 255, 120), -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # 3. Đưa cử chỉ vào bộ giải mã Morse
        action_triggered, progress = morse_engine.process_gesture(detected_gesture)

        # 4. Vẽ giao diện HUD trực quan
        draw_hud(frame, morse_engine, detected_gesture, progress, is_simulated=is_simulated)

        # Hiển thị cửa sổ
        cv2.imshow("Nhan Dien Cu Chi Ban Tay & Giai Ma Morse - YOLO", frame)
        key = cv2.waitKey(1) & 0xFF

        # Xử lý phím tắt điều khiển
        if key == ord('q') or key == 27:
            break
        elif key == ord('c') or key == ord('C'):
            morse_engine.reset()

        # Phím giả lập (khi chưa train model hoặc muốn test tay)
        if key == ord('1'):
            simulated_gesture = "fist"
        elif key == ord('2'):
            simulated_gesture = "palm"
        elif key == ord('3'):
            simulated_gesture = "ok"
        elif key in [ord('0'), ord('`'), 32]:  # Nhả tay (Space, phím 0, phím `)
            simulated_gesture = None

    cap.release()
    cv2.destroyAllWindows()
    print("\n[THÔNG BÁO] Đã đóng chương trình.")

if __name__ == "__main__":
    main()