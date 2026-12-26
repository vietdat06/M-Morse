"""
Script huấn luyện mô hình PyTorch Bi-LSTM cho nhận diện cử chỉ mã Morse.
Hỗ trợ chia tập train/val phân tầng (Stratified Split), tối ưu AdamW,
Lưu trọng số tốt nhất (Best Model Checkpoint) và xuất báo cáo đánh giá.
"""

import io
import os
import sys
import glob
import numpy as np

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from config import (
    ACTIONS,
    LABEL_TO_IDX,
    DATA_DIR,
    MODEL_PATH,
    INPUT_SIZE,
    HIDDEN_SIZE,
    NUM_LAYERS,
    NUM_CLASSES,
    DROPOUT,
    BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    DEVICE
)
from model import BiLSTMClassifier, save_checkpoint


class MorseGestureDataset(Dataset):
    def __init__(self, sequences: list, labels: list, augment: bool = False):
        self.sequences = sequences
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        seq = self.sequences[index].copy()
        label = self.labels[index]

        # Tăng cường dữ liệu (Data Augmentation): Thêm nhiễu Gaussian nhẹ trong lúc huấn luyện
        if self.augment:
            noise = np.random.normal(0, 0.015, seq.shape).astype(np.float32)
            seq = seq + noise

        seq_tensor = torch.tensor(seq, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)
        return seq_tensor, label_tensor


def load_dataset_from_disk():
    """Tải tất cả các file .npy từ thư mục data."""
    sequences = []
    labels = []

    print("[INFO] Đang quét và tải dữ liệu từ thư mục:", DATA_DIR)
    for action in ACTIONS:
        action_dir = os.path.join(DATA_DIR, action)
        pattern = os.path.join(action_dir, "*.npy")
        files = glob.glob(pattern)

        print(f"  - Lớp [{action}]: tìm thấy {len(files)} chuỗi mẫu.")
        if len(files) == 0:
            print(f"    ⚠️ [CẢNH BÁO] Lớp [{action}] hiện CHƯA CÓ mẫu nào trong '{action_dir}'.")
        for filepath in files:
            data = np.load(filepath)
            sequences.append(data)
            labels.append(LABEL_TO_IDX[action])

    if len(sequences) == 0:
        raise ValueError(
            f"[ERROR] Chưa có dữ liệu trong {DATA_DIR}! Hãy chạy 'python collect_data.py' trước để thu thập dữ liệu."
        )

    return np.array(sequences, dtype=np.float32), np.array(labels, dtype=np.int64)


def train_model():
    print(f"\n[INFO] Đang sử dụng thiết bị tính toán: {DEVICE}")

    # 1. Tải dữ liệu
    X, y = load_dataset_from_disk()
    print(f"[INFO] Tổng số mẫu: {len(X)} | Kích thước mỗi mẫu: {X.shape[1:]}")

    # 2. Chia tập Train / Validation (80% Train, 20% Val)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
    print(f"[INFO] Kích thước tập Train: {len(X_train)} | Kích thước tập Val: {len(X_val)}")

    train_dataset = MorseGestureDataset(X_train, y_train, augment=True)
    val_dataset = MorseGestureDataset(X_val, y_val, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. Khởi tạo mô hình Bi-LSTM
    model = BiLSTMClassifier(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_acc = 0.0

    print("\n" + "="*60)
    print("   BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH BI-LSTM")
    print("="*60)

    for epoch in range(1, NUM_EPOCHS + 1):
        # --- TRAIN PHASE ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        total_train = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == targets.data).item()
            total_train += inputs.size(0)

        epoch_train_loss = train_loss / total_train
        epoch_train_acc = train_correct / total_train

        # --- VALIDATION PHASE ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        total_val = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == targets.data).item()
                total_val += inputs.size(0)

        epoch_val_loss = val_loss / total_val
        epoch_val_acc = val_correct / total_val

        scheduler.step(epoch_val_loss)

        if epoch % 5 == 0 or epoch == 1 or epoch == NUM_EPOCHS:
            print(
                f"Epoch [{epoch:03d}/{NUM_EPOCHS:03d}] "
                f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc*100:.2f}% | "
                f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc*100:.2f}%"
            )

        # Lưu checkpoint khi đạt Val Acc cao nhất
        if epoch_val_acc >= best_val_acc:
            best_val_acc = epoch_val_acc
            save_checkpoint(model, MODEL_PATH)

    print("\n" + "="*60)
    print(f"[HOÀN TẤT] Huấn luyện kết thúc! Độ chính xác Val Acc cao nhất: {best_val_acc*100:.2f}%")
    print(f"[INFO] Trọng số tối ưu đã được lưu tại: {MODEL_PATH}")

    # ĐÁNH GIÁ CHI TIẾT TRÊN TẬP VALIDATION
    print("\n[ĐÁNH GIÁ CHI TIẾT TRÊN TẬP VALIDATION]")
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())

    print("\nBáo cáo phân loại (Classification Report):")
    labels_list = list(range(len(ACTIONS)))
    print(classification_report(all_targets, all_preds, labels=labels_list, target_names=ACTIONS, digits=4, zero_division=0))

    print("Ma trận nhầm lẫn (Confusion Matrix):")
    print(confusion_matrix(all_targets, all_preds, labels=labels_list))


if __name__ == "__main__":
    train_model()
