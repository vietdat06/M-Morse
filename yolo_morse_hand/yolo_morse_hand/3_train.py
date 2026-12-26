import os
import torch
from ultralytics import YOLO
from config import BASE_DIR, DATA_YAML_PATH, BASE_YOLO_MODEL

def train_model(epochs=35, imgsz=640, batch_size=8):
    print("="*60)
    print(" BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN YOLO CHO CỬ CHỈ BÀN TAY")
    print("="*60)

    # Kiểm tra file config dữ liệu
    if not os.path.exists(DATA_YAML_PATH):
        print(f"[LỖI] Không tìm thấy file {DATA_YAML_PATH}")
        print("-> Vui lòng chạy 'python 2_prepare_data.py' trước để chuẩn bị dataset!")
        return

    # Kiểm tra phần cứng (GPU CUDA hay CPU)
    has_cuda = torch.cuda.is_available()
    device = "0" if has_cuda else "cpu"
    device_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    print(f"[*] Thiết bị huấn luyện phát hiện: {device_name} (device={device})")
    print(f"[*] Mô hình cơ sở: {BASE_YOLO_MODEL} (Pre-trained Nano)")
    print(f"[*] Số Epochs: {epochs} | Kích thước ảnh: {imgsz}x{imgsz} | Batch size: {batch_size}")
    print("="*60 + "\n")

    # Khởi tạo mô hình YOLO
    # Ultralytics sẽ tự động tải trọng số ban đầu (khoảng 6MB) nếu máy chưa có
    model = YOLO(BASE_YOLO_MODEL)

    project_dir = os.path.join(BASE_DIR, "runs", "detect")

    # Bắt đầu huấn luyện
    print("[*] Đang huấn luyện... Máy tính sẽ phân tích từng pixel và học các đặc trưng của bàn tay...")
    results = model.train(
        data=DATA_YAML_PATH,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        project=project_dir,
        name="hand_morse_model",
        exist_ok=True,         # Ghi đè lên thư mục cũ nếu train lại
        verbose=True,
        workers=2              # Giữ ổn định trên Windows
    )

    best_weight_path = os.path.join(project_dir, "hand_morse_model", "weights", "best.pt")
    print("\n" + "="*60)
    print(" HUẤN LUYỆN HOÀN TẤT THÀNH CÔNG!")
    print("="*60)
    print(f"[*] Trọng số mô hình tốt nhất (Best Model) đã được lưu tại:")
    print(f"    --> {best_weight_path}")
    print("="*60)
    print("Bây giờ bạn có thể khởi động hệ thống giải mã Morse thời gian thực bằng lệnh:")
    print("python 4_run_morse_webcam.py")
    print("="*60)

if __name__ == "__main__":
    train_model()
