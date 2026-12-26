"""
Định nghĩa kiến trúc mạng Bi-LSTM (Bidirectional Long Short-Term Memory)
để phân loại chuỗi cử chỉ thời gian thực từ tọa độ MediaPipe Hand Landmarks.
"""

import io
import os
import sys
import torch
import torch.nn as nn

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from config import INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES, DROPOUT


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        input_size: int = INPUT_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        num_classes: int = NUM_CLASSES,
        dropout: float = DROPOUT
    ):
        super(BiLSTMClassifier, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        # Lớp Bi-LSTM 2 chiều
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Lớp phân loại hoàn toàn kết nối (Dense / Fully-Connected)
        # Vì Bi-LSTM có 2 chiều (tiến và lùi), đầu ra mỗi bước thời gian là hidden_size * 2
        lstm_out_dim = hidden_size * 2

        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: (batch_size, sequence_length, input_size) = (B, 30, 63)
        """
        # lstm_out: (B, seq_len, hidden_size * 2)
        lstm_out, _ = self.lstm(x)

        # Trích xuất đặc trưng toàn chuỗi bằng Global Average Pooling (trung bình theo chiều thời gian)
        # Cách này giúp mô hình chống chịu tốt với sự lệch nhịp thời gian trong cửa sổ 30 frame
        pooled = torch.mean(lstm_out, dim=1)  # shape: (B, hidden_size * 2)

        # Đưa qua tầng phân loại
        logits = self.classifier(pooled)       # shape: (B, num_classes)
        return logits


def save_checkpoint(model: nn.Module, save_path: str):
    """Lưu trọng số mô hình."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"[INFO] Saved model checkpoint to: {save_path}")


def load_checkpoint(model: nn.Module, load_path: str, device: str = "cpu") -> nn.Module:
    """Tải trọng số mô hình vào kiến trúc đã định nghĩa."""
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"[ERROR] Model file not found at: {load_path}")
    state_dict = torch.load(load_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"[INFO] Loaded model successfully from: {load_path}")
    return model


if __name__ == "__main__":
    # Test kích thước mạng với dữ liệu giả lập (dummy test)
    dummy_input = torch.randn(4, 30, 63)
    net = BiLSTMClassifier()
    out = net(dummy_input)
    print(f"[TEST] Input shape: {dummy_input.shape}")
    print(f"[TEST] Output logits shape: {out.shape} (Dự kiến: (4, {NUM_CLASSES}))")
