import os
import shutil
import random
import yaml
from config import BASE_DIR, DATASET_DIR, RAW_IMAGES_DIR, CLASSES

def prepare_yolo_dataset(train_ratio=0.8):
    print("="*60)
    print(" BẮT ĐẦU CHUẨN BỊ TẬP DỮ LIỆU HUẤN LUYỆN YOLO")
    print("="*60)

    # Thư mục đích chuẩn YOLO
    images_train_dir = os.path.join(DATASET_DIR, "images", "train")
    images_val_dir = os.path.join(DATASET_DIR, "images", "val")
    labels_train_dir = os.path.join(DATASET_DIR, "labels", "train")
    labels_val_dir = os.path.join(DATASET_DIR, "labels", "val")

    # Tạo các thư mục nếu chưa có
    for d in [images_train_dir, images_val_dir, labels_train_dir, labels_val_dir]:
        os.makedirs(d, exist_ok=True)

    # Tìm kiếm các cặp file ảnh (.jpg/.png) và nhãn tương ứng (.txt)
    # Hỗ trợ tìm trong RAW_IMAGES_DIR hoặc thư mục labeled
    all_pairs = []

    # Quét tất cả file trong raw_images và thư mục con
    for root, _, files in os.walk(RAW_IMAGES_DIR):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, file)
                base_name = os.path.splitext(file)[0]
                txt_path = os.path.join(root, f"{base_name}.txt")

                if os.path.exists(txt_path):
                    all_pairs.append((img_path, txt_path))

    total_samples = len(all_pairs)
    print(f"[*] Tìm thấy tổng cộng: {total_samples} ảnh đã được gán nhãn (.txt).")

    if total_samples == 0:
        print("\n[CHÚ Ý QUAN TRỌNG]")
        print("Chưa tìm thấy file nhãn (.txt) nào đi kèm với ảnh trong thư mục:", RAW_IMAGES_DIR)
        print("-> Bạn cần gán nhãn cho ảnh trước khi chia tập dữ liệu.")
        print("-> Hãy làm theo hướng dẫn gán nhãn bằng LabelImg hoặc công cụ gán nhãn tích hợp sẵn!")
        return False

    # Xáo trộn ngẫu nhiên để chia tập khách quan
    random.seed(42)
    random.shuffle(all_pairs)

    split_idx = int(total_samples * train_ratio)
    train_pairs = all_pairs[:split_idx]
    val_pairs = all_pairs[split_idx:]

    print(f"[*] Phân chia: {len(train_pairs)} mẫu cho TRAIN (80%), {len(val_pairs)} mẫu cho VAL (20%).")

    # Copy vào images/train và labels/train
    for img_path, txt_path in train_pairs:
        fname = os.path.basename(img_path)
        tname = os.path.basename(txt_path)
        shutil.copy2(img_path, os.path.join(images_train_dir, fname))
        shutil.copy2(txt_path, os.path.join(labels_train_dir, tname))

    # Copy vào images/val và labels/val
    for img_path, txt_path in val_pairs:
        fname = os.path.basename(img_path)
        tname = os.path.basename(txt_path)
        shutil.copy2(img_path, os.path.join(images_val_dir, fname))
        shutil.copy2(txt_path, os.path.join(labels_val_dir, tname))

    # Tạo file data.yaml
    yaml_data = {
        'path': DATASET_DIR.replace("\\", "/"),
        'train': 'images/train',
        'val': 'images/val',
        'names': {i: name for i, name in enumerate(CLASSES)}
    }

    yaml_file_path = os.path.join(DATASET_DIR, "data.yaml")
    with open(yaml_file_path, 'w', encoding='utf-8') as f:
        yaml.dump(yaml_data, f, sort_keys=False, default_flow_style=False)

    print(f"[THÀNH CÔNG] Đã tạo file cấu hình YOLO tại: {yaml_file_path}")
    print("\nNội dung data.yaml:")
    print("="*40)
    with open(yaml_file_path, 'r', encoding='utf-8') as f:
        print(f.read())
    print("="*40)
    print("Bạn đã sẵn sàng để chạy bước tiếp theo: python 3_train.py")
    return True

if __name__ == "__main__":
    prepare_yolo_dataset()
