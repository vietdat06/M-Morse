"""
Pipeline huấn luyện mô hình ST-GCN hoàn chỉnh bằng PyTorch.

Thành phần tích hợp đầy đủ:
- Train / Validation / Held-out Test split (70% / 15% / 15%).
- Augmentation chỉ áp dụng trên tập Train.
- CrossEntropyLoss + AdamW + CosineAnnealingLR.
- Hỗ trợ AMP (mixed precision) tự động khi có GPU CUDA.
- Early Stopping theo `val_loss` để tránh overfitting.
- Lưu trọng số tốt nhất tại `weights/stgcn/best_stgcn.pth`.
- Tính đầy đủ Accuracy, Precision, Recall, F1-score, Confusion Matrix trên tập Test.
- Lưu báo cáo JSON và biểu đồ Confusion Matrix vào `outputs/results/`.
- KHÔNG tự sinh dữ liệu giả: nếu chưa có đủ mẫu `.npz` sẽ báo rõ cách thu thập.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.settings import (
    CLASSES,
    DATA_LANDMARKS_DIR,
    RESULTS_DIR,
    STGCN_BEST_PATH,
    ensure_project_dirs,
)
from models.stgcn_model import HandSTGCN, count_parameters
from training.dataset import (
    HandLandmarkDataset,
    load_landmark_file_list,
    split_dataset_paths,
)
from utils.device import get_device_label, resolve_device
from utils.logger import get_logger
from utils.metrics import compute_classification_metrics

logger = get_logger("TrainSTGCN")


def _save_confusion_matrix_plot(cm: List[List[int]], out_path: Path) -> None:
    """Vẽ và lưu ảnh ma trận nhầm lẫn (Confusion Matrix)."""
    arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=120)
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels([c.upper() for c in CLASSES])
    ax.set_yticklabels([c.upper() for c in CLASSES])
    ax.set_xlabel("Nhãn dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thật (Ground Truth)")
    ax.set_title("ST-GCN Confusion Matrix (Held-out Test)")

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def train_stgcn(
    landmarks_dir: Path = DATA_LANDMARKS_DIR,
    save_path: Path = STGCN_BEST_PATH,
    seq_len: int = 24,
    epochs: int = 60,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    base_channels: int = 64,
    temporal_kernel: int = 5,
    dropout: float = 0.25,
    preferred_device: str = "auto",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Huấn luyện mô hình ST-GCN trên dữ liệu `.npz` thật trong `data/landmarks/`.

    Các siêu tham số chính:
    - seq_len (T): độ dài chuỗi frame (16/24/32).
    - epochs: số vòng lặp tối đa qua toàn bộ tập Train.
    - batch_size: số mẫu mỗi lần cập nhật gradient (16 là cân bằng tốt cho dataset vừa/nhỏ).
    - learning_rate: tốc độ học cho AdamW (1e-3 là mức chuẩn ổn định).
    - weight_decay: hệ số điều chuẩn L2 giúp hạn chế overfitting.
    - patience: số epoch liên tiếp không cải thiện `val_loss` trước khi dừng sớm (Early Stopping).
    """
    ensure_project_dirs()

    def emit(msg: str) -> None:
        logger.info(msg)
        if progress_cb is not None:
            progress_cb(msg)

    paths, labels = load_landmark_file_list(landmarks_dir)
    class_counts = {c: labels.count(i) for i, c in enumerate(CLASSES)}
    emit(f"Tìm thấy {len(paths)} mẫu landmark thật: {class_counts}")

    missing_classes = [c for c, cnt in class_counts.items() if cnt < 3]
    if missing_classes or len(paths) < 9:
        raise ValueError(
            f"Chưa đủ dữ liệu landmark để huấn luyện ST-GCN! Phân bố hiện tại: {class_counts}.\n"
            "Mỗi lớp (fist, palm, ok) cần ít nhất 3 mẫu (khuyến nghị 30-60 mẫu/lớp).\n"
            "Hãy bấm nút DATA COLLECTION trên GUI hoặc chạy: python -m training.collect_data"
        )

    x_tr, y_tr, x_va, y_va, x_te, y_te = split_dataset_paths(paths, labels)
    emit(f"Chia dữ liệu: Train={len(x_tr)} | Val={len(x_va)} | Test={len(x_te)}")

    train_ds = HandLandmarkDataset(x_tr, y_tr, seq_len=seq_len, augment=True)
    val_ds = HandLandmarkDataset(x_va, y_va, seq_len=seq_len, augment=False)
    test_ds = HandLandmarkDataset(x_te, y_te, seq_len=seq_len, augment=False)

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=min(batch_size, len(test_ds)), shuffle=False)

    device = resolve_device(preferred_device)
    use_amp = device.type == "cuda" and torch.cuda.is_available()
    emit(f"Thiết bị huấn luyện: {get_device_label(device)} | AMP={use_amp}")

    model = HandSTGCN(
        in_channels=3,
        num_classes=len(CLASSES),
        base_channels=base_channels,
        temporal_kernel=temporal_kernel,
        dropout=dropout,
    ).to(device)
    emit(f"Số tham số ST-GCN: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    t_start = time.perf_counter()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x_batch)
                loss = criterion(logits, y_batch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += loss.item() * y_batch.size(0)
            tr_correct += (logits.argmax(dim=1) == y_batch).sum().item()
            tr_total += y_batch.size(0)

        scheduler.step()
        train_loss = tr_loss_sum / max(1, tr_total)
        train_acc = tr_correct / max(1, tr_total)

        # Validation
        model.eval()
        va_loss_sum = 0.0
        va_correct = 0
        va_total = 0
        with torch.inference_mode():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                va_loss_sum += loss.item() * y_batch.size(0)
                va_correct += (logits.argmax(dim=1) == y_batch).sum().item()
                va_total += y_batch.size(0)

        val_loss = va_loss_sum / max(1, va_total)
        val_acc = va_correct / max(1, va_total)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(round(val_acc, 4))

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_config": {
                        "in_channels": 3,
                        "num_classes": len(CLASSES),
                        "base_channels": base_channels,
                        "temporal_kernel": temporal_kernel,
                        "dropout": dropout,
                        "seq_len": seq_len,
                        "classes": CLASSES,
                    },
                    "best_epoch": best_epoch,
                    "best_val_loss": round(best_val_loss, 5),
                },
                save_path,
            )
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or epochs_no_improve == 0:
            emit(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
                f"val_loss={val_loss:.4f} acc={val_acc:.3f}"
            )

        if epochs_no_improve >= patience:
            emit(f"Early Stopping kích hoạt tại epoch {epoch} (không cải thiện {patience} epoch).")
            break

    train_duration_sec = round(time.perf_counter() - t_start, 2)

    # Đánh giá trên held-out Test set bằng checkpoint tốt nhất
    ckpt = torch.load(str(save_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.inference_mode():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            preds = model(x_batch).argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(y_batch.tolist())

    test_metrics = compute_classification_metrics(y_true, y_pred, CLASSES)
    cm_path = RESULTS_DIR / "stgcn_confusion_matrix.png"
    _save_confusion_matrix_plot(test_metrics["confusion_matrix"], cm_path)

    report = {
        "model": "ST-GCN",
        "weights_path": str(save_path),
        "device": get_device_label(device),
        "train_duration_sec": train_duration_sec,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "dataset_counts": class_counts,
        "split": {"train": len(x_tr), "val": len(x_va), "test": len(x_te)},
        "hyperparameters": {
            "seq_len": seq_len,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "patience": patience,
            "base_channels": base_channels,
            "temporal_kernel": temporal_kernel,
            "dropout": dropout,
        },
        "test_metrics": test_metrics,
        "history": history,
    }

    report_path = RESULTS_DIR / "stgcn_training_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    emit(
        f"Hoàn tất! Test Accuracy={test_metrics['accuracy']:.4f} | "
        f"Macro F1={test_metrics['f1_macro']:.4f} | Lưu tại: {save_path}"
    )
    return report


if __name__ == "__main__":
    train_stgcn()
