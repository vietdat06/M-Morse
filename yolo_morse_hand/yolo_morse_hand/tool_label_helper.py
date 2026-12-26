import cv2
import os
import glob
from config import RAW_IMAGES_DIR, CLASSES

# Biến toàn cục cho việc vẽ chuột
drawing = False
ix, iy = -1, -1
current_box = None  # (x1, y1, x2, y2)

def mouse_callback(event, x, y, flags, param):
    global ix, iy, drawing, current_box

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        current_box = (x, y, x, y)

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            current_box = (min(ix, x), min(iy, y), max(ix, x), max(iy, y))

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        current_box = (min(ix, x), min(iy, y), max(ix, x), max(iy, y))

def save_yolo_label(txt_path, class_id, box, img_w, img_h):
    """
    Chuyển đổi tọa độ pixel (x1, y1, x2, y2) sang định dạng chuẩn YOLO:
    <class_id> <x_center> <y_center> <width> <height> (chuẩn hóa từ 0.0 -> 1.0)
    """
    x1, y1, x2, y2 = box
    box_w = abs(x2 - x1)
    box_h = abs(y2 - y1)
    
    if box_w < 5 or box_h < 5:
        return False  # Hộp quá bé coi như không hợp lệ

    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    nw = box_w / float(img_w)
    nh = box_h / float(img_h)

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
    return True

def main():
    global current_box

    # Tập hợp tất cả các ảnh
    all_images = []
    for cls_idx, cls_name in enumerate(CLASSES):
        cls_dir = os.path.join(RAW_IMAGES_DIR, cls_name)
        if not os.path.exists(cls_dir):
            continue
        for ext in ('*.jpg', '*.jpeg', '*.png'):
            for img_path in glob.glob(os.path.join(cls_dir, ext)):
                all_images.append((img_path, cls_idx, cls_name))

    if not all_images:
        print("[LỖI] Chưa có ảnh nào trong thư mục:", RAW_IMAGES_DIR)
        print("-> Vui lòng chạy 'python 1_collect_images.py' trước để chụp ảnh!")
        return

    print("="*60)
    print(" CÔNG CỤ GÁN NHÃN BÀN TAY SIÊU TỐC CHO YOLO")
    print("="*60)
    print(f"Tổng số ảnh tìm thấy: {len(all_images)}")
    print(" - Kéo chuột trái : Vẽ khung quanh bàn tay")
    print(" - Nhấn SPACE     : Lưu nhãn và chuyển sang ảnh tiếp theo")
    print(" - Nhấn 'r'       : Vẽ lại khung")
    print(" - Nhấn 's'       : Bỏ qua ảnh này")
    print(" - Nhấn 'q'       : Thoát công cụ")
    print("="*60)

    window_name = "Cong Cu Gan Nhan YOLO - Keo Chuot De Chon Ban Tay"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    idx = 0
    while idx < len(all_images):
        img_path, cls_idx, cls_name = all_images[idx]
        base_name = os.path.splitext(img_path)[0]
        txt_path = f"{base_name}.txt"

        img = cv2.imread(img_path)
        if img is None:
            idx += 1
            continue

        img_h, img_w = img.shape[:2]
        current_box = None

        # Nếu đã có file nhãn từ trước, load lại để người dùng xem/sửa
        if os.path.exists(txt_path):
            try:
                with open(txt_path, 'r', encoding='utf-8') as f:
                    line = f.readline().strip()
                    if line:
                        parts = list(map(float, line.split()))
                        if len(parts) >= 5:
                            _, cx, cy, nw, nh = parts[:5]
                            w_px = nw * img_w
                            h_px = nh * img_h
                            x1 = int(cx * img_w - w_px / 2)
                            y1 = int(cy * img_h - h_px / 2)
                            x2 = int(x1 + w_px)
                            y2 = int(y1 + h_px)
                            current_box = (x1, y1, x2, y2)
            except Exception:
                pass

        while True:
            display_img = img.copy()

            # Vẽ thanh thông tin phía trên
            cv2.rectangle(display_img, (0, 0), (img_w, 70), (25, 25, 25), -1)
            info_text = f"[{idx + 1}/{len(all_images)}] Cu chi: {cls_name.upper()} (Class ID: {cls_idx})"
            cv2.putText(display_img, info_text, (15, 30), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 255, 255), 2)
            
            help_text = "[Keo chuot] Ve | [SPACE] Luu & Tiep | [R] Ve lai | [S] Bo qua | [Q] Thoat"
            cv2.putText(display_img, help_text, (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

            # Vẽ khung bounding box nếu có
            if current_box:
                x1, y1, x2, y2 = current_box
                cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                tag = f"{cls_name} (ID: {cls_idx})"
                cv2.rectangle(display_img, (x1, max(0, y1 - 25)), (x1 + 180, y1), (0, 255, 0), -1)
                cv2.putText(display_img, tag, (x1 + 5, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

            cv2.imshow(window_name, display_img)
            key = cv2.waitKey(20) & 0xFF

            if key == ord('q') or key == 27:
                cv2.destroyAllWindows()
                print("\n[THÔNG BÁO] Đã thoát công cụ gán nhãn.")
                return

            elif key == ord('s') or key == ord('S'):  # Skip
                idx += 1
                break

            elif key == ord('r') or key == ord('R'):  # Reset
                current_box = None

            elif key == 32 or key == 13:  # SPACE hoặc ENTER
                if current_box:
                    ok = save_yolo_label(txt_path, cls_idx, current_box, img_w, img_h)
                    if ok:
                        print(f"[OK] Đã gán nhãn: {os.path.basename(img_path)} -> {cls_name}")
                        idx += 1
                        break
                    else:
                        print("[!] Khung quá nhỏ, hãy kéo chuột vẽ lại!")
                else:
                    print("[!] Hãy kéo chuột để vẽ khung quanh bàn tay trước khi nhấn SPACE!")

    cv2.destroyAllWindows()
    print("\n[HOÀN TẤT] Bạn đã duyệt hết toàn bộ ảnh!")
    print("Bây giờ bạn có thể chạy: python 2_prepare_data.py để chia tập Train/Val!")

if __name__ == "__main__":
    main()
