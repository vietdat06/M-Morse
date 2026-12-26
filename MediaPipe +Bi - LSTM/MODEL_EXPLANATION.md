# GIẢI THÍCH CHI TIẾT SOURCE CODE FILE `model.py`
## Hệ Thống Nhận Diện Mã Morse Bằng Cử Chỉ Bàn Tay (MediaPipe + Bi-LSTM)

Tài liệu này phân tích chi tiết từng đoạn code, cấu trúc lớp, cơ chế toán học và chức năng của các thành phần trong tệp [`model.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/model.py).

---

## 📌 1. Tổng quan Kiến Trúc Mô Hình

Mô hình được xây dựng trên framework **PyTorch**, có tên lớp là `BiLSTMClassifier`. Nhiệm vụ của mô hình là tiếp nhận chuỗi 30 khung hình chứa các tọa độ khung xương bàn tay (Hand Landmarks) từ MediaPipe và phân loại xem người dùng đang thực hiện cử chỉ nào trong 4 lớp:
- `dot`: Chạm ngón trỏ và ngón cái (Pinch: '.').
- `dash`: Chụm ngón cái và ngón giữa ('_').
- `commit`: Xòe bàn tay (xác nhận, dịch mã Morse sang ký tự).
- `idle`: Bàn tay thả lỏng / trạng thái nghỉ (chờ cử chỉ tiếp theo).

### Sơ đồ luồng dữ liệu (Dataflow):
```
Đầu vào: Tensor (Batch, 30 frame, 63 đặc trưng)
   │
   ▼
[Lớp Bi-LSTM 2 tầng, hidden_size=128, bidirectional=True]
   │  Output: (Batch, 30 frame, 256 chiều)
   ▼
[Global Average Pooling theo trục thời gian: torch.mean(dim=1)]
   │  Output: (Batch, 256 chiều)
   ▼
[Tầng Tuyến Tính Linear 256 -> 64]
   │
   ▼
[Chuẩn hóa Batch: BatchNorm1d(64)]
   │
   ▼
[Hàm kích hoạt phi tuyến: ReLU()]
   │
   ▼
[Tầng chống quá khớp: Dropout(p=0.3)]
   │
   ▼
[Tầng Phân Loại Linear 64 -> NUM_CLASSES (4)]
   │
   ▼
Đầu ra: Logits (Batch, 4 lớp) -> Softmax -> Xác suất từng cử chỉ
```

---

## 🔍 2. Phân Tích Chi Tiết Từng Đoạn Code

### Đoạn 1: Khai báo thư viện và Cấu hình môi trường (Dòng 1 – 16)

```python
import os
import sys
import torch
import torch.nn as nn

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from config import INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES, DROPOUT
```

* **Đoạn code này để làm gì?**
  * Nạp các thư viện nền tảng: `os` (thao tác tệp/đường dẫn), `sys` (hệ thống), `torch` và `torch.nn` (xây dựng mạng nơ-ron).
  * Cấu hình lại chuẩn mã hóa của console thành `UTF-8` (`sys.stdout.reconfigure`).
  * Nạp các siêu tham số tập trung từ [`config.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/config.py).
* **Code này có chức năng gì?**
  * `torch.nn`: Cung cấp các lớp mạng cơ bản như `nn.LSTM`, `nn.Linear`, `nn.BatchNorm1d`, `nn.Dropout`, `nn.ReLU`.
  * `sys.stdout.reconfigure(...)`: **Rất quan trọng trên hệ điều hành Windows**, giúp ngăn chặn triệt để lỗi sập chương trình `UnicodeEncodeError: 'charmap' codec can't encode...` khi in các thông báo log tiếng Việt ra PowerShell/CMD.
  * Việc nạp tham số từ `config.py` đảm bảo tính nhất quán: khi bạn thay đổi số lớp cử chỉ hoặc số chiều đặc trưng trong `config.py`, mô hình sẽ tự động cập nhật mà không cần sửa code mạng thủ công.

---

### Đoạn 2: Khởi tạo Kiến Trúc Mạng - `__init__` (Dòng 18 – 33)

```python
class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        input_size: int = INPUT_SIZE,      # 63 (21 landmarks x 3 trục x,y,z)
        hidden_size: int = HIDDEN_SIZE,    # 128
        num_layers: int = NUM_LAYERS,      # 2 tầng LSTM
        num_classes: int = NUM_CLASSES,    # 4 lớp cử chỉ
        dropout: float = DROPOUT           # 0.3
    ):
        super(BiLSTMClassifier, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
```

* **Đoạn code này để làm gì?**
  * Khai báo lớp `BiLSTMClassifier` kế thừa từ `nn.Module` (lớp cơ sở cho mọi mạng nơ-ron trong PyTorch).
  * Định nghĩa hàm khởi tạo `__init__` với các tham số mặc định được truyền từ `config.py`.
* **Code này có chức năng gì?**
  * Lưu trữ các siêu tham số của mô hình vào các biến thành viên (`self.*`).
  * `super(BiLSTMClassifier, self).__init__()`: Kích hoạt cơ chế đăng ký tham số (weights & biases) của PyTorch để mô hình có thể tự động tính đạo hàm ngược (Backpropagation) và cập nhật trọng số khi huấn luyện.

---

### Đoạn 3: Tầng Bi-LSTM 2 Chiều (Dòng 34 – 43)

```python
        # Lớp Bi-LSTM 2 chiều
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
```

* **Đoạn code này để làm gì?**
  * Khởi tạo khối nơ-ron hồi quy **Bi-LSTM (Bidirectional Long Short-Term Memory)**.
* **Code này có chức năng gì?**
  * `input_size=63`: Mỗi khung hình bàn tay có 21 điểm landmark, mỗi điểm gồm 3 tọa độ $(x, y, z)$, tổng cộng là $21 \times 3 = 63$ số thực đầu vào.
  * `hidden_size=128`: Mỗi cell LSTM chứa 128 nơ-ron trạng thái ẩn (hidden state) để ghi nhớ quy luật chuyển động.
  * `num_layers=2`: Xếp chồng 2 lớp LSTM lên nhau (Stacked LSTM). Lớp thứ nhất học các biến đổi vi mô giữa các khung hình liền kề; lớp thứ hai học ngữ nghĩa toàn cục của cử chỉ.
  * `batch_first=True`: Quy định dữ liệu đầu vào có định dạng `(Batch_Size, Sequence_Length, Features)` thay vì `(Sequence_Length, Batch_Size, Features)`. Điều này giúp code trực quan và đồng bộ với cách xử lý tensor của NumPy/PyTorch.
  * `bidirectional=True` (**Cốt lõi của Bi-LSTM**):
    * Một nhánh LSTM đọc chuỗi từ **khung hình 1 $\rightarrow$ khung hình 30** (chiều xuôi thời gian - Forward).
    * Một nhánh LSTM đọc ngược từ **khung hình 30 $\rightarrow$ khung hình 1** (chiều ngược thời gian - Backward).
    * **Ưu điểm vượt trội**: Nhận diện cử chỉ động cần nắm bắt cả điểm bắt đầu (ví dụ: ngón tay bắt đầu co lại) và điểm kết thúc (hai đầu ngón tay tiếp xúc nhau). Bi-LSTM giúp mô hình hiểu trọn vẹn ngữ cảnh hai chiều của toàn bộ cử chỉ.
  * `dropout=0.3`: Ngắt kết nối ngẫu nhiên 30% giữa tầng LSTM 1 và tầng LSTM 2 để ngăn mô hình bị học vẹt (overfitting).

---

### Đoạn 4: Tầng Phân Loại Kết Nối Đầy Đủ - Fully Connected Classifier (Dòng 44 – 54)

```python
        # Lớp phân loại hoàn toàn kết nối (Dense / Fully-Connected)
        # Vì Bi-LSTM có 2 chiều (tiến và lùi), đầu ra mỗi bước thời gian là hidden_size * 2
        lstm_out_dim = hidden_size * 2  # 128 * 2 = 256

        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
```

* **Đoạn code này để làm gì?**
  * Chuyển đổi các đặc trưng trừu tượng mà Bi-LSTM trích xuất được thành xác suất quyết định cho 4 lớp cử chỉ.
* **Code này có chức năng gì?**
  * `lstm_out_dim = hidden_size * 2 = 256`: Do mô hình chạy 2 chiều song song, vector đặc trưng của mỗi bước thời gian là sự kết hợp giữa 128 nơ-ron chiều xuôi và 128 nơ-ron chiều ngược, tổng cộng là 256 chiều.
  * `nn.Linear(256, 64)`: Chiếu giảm chiều dữ liệu từ không gian 256 xuống 64 đặc trưng cô đọng.
  * `nn.BatchNorm1d(64)`: **Chuẩn hóa Batch (Batch Normalization)**, giúp phân phối giá trị đầu ra luôn ổn định quanh trung bình 0 và phương sai 1, tăng tốc độ hội tụ khi train và chống bão hòa gradient.
  * `nn.ReLU()`: Hàm kích hoạt phi tuyến tính $f(x) = \max(0, x)$, giúp mạng học được các quan hệ phi tuyến phức tạp giữa các khớp ngón tay.
  * `nn.Dropout(0.3)`: Vô hiệu hóa ngẫu nhiên 30% nơ-ron trong quá trình train để đảm bảo mô hình không quá phụ thuộc vào một số ít đặc trưng cụ thể.
  * `nn.Linear(64, num_classes)`: Tầng quyết định cuối cùng, đưa ra điểm số (logits) cho 4 lớp: `[dot, dash, commit, idle]`.

---

### Đoạn 5: Hàm Lan Truyền Xuôi - `forward` (Dòng 56 – 69)

```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: (batch_size, sequence_length, input_size) = (B, 30, 63)
        """
        # lstm_out: (B, seq_len, hidden_size * 2) = (B, 30, 256)
        lstm_out, _ = self.lstm(x)

        # Trích xuất đặc trưng toàn chuỗi bằng Global Average Pooling (trung bình theo chiều thời gian)
        # Cách này giúp mô hình chống chịu tốt với sự lệch nhịp thời gian trong cửa sổ 30 frame
        pooled = torch.mean(lstm_out, dim=1)  # shape: (B, 256)

        # Đưa qua tầng phân loại
        logits = self.classifier(pooled)       # shape: (B, num_classes)
        return logits
```

* **Đoạn code này để làm gì?**
  * Thực thi luồng xử lý dữ liệu từ lúc nhận chuỗi cử chỉ đầu vào cho đến khi ra kết quả dự đoán.
* **Code này có chức năng gì?**
  * `lstm_out, _ = self.lstm(x)`: Đưa tensor `(B, 30, 63)` qua tầng Bi-LSTM, thu được ma trận đặc trưng `lstm_out` có kích thước `(B, 30, 256)`.
  * `pooled = torch.mean(lstm_out, dim=1)` (**Kỹ thuật Global Average Pooling theo chiều thời gian**):
    * Thay vì chỉ lấy khung hình cuối cùng (`lstm_out[:, -1, :]`), ta tính trung bình cộng toàn bộ 30 khung hình theo trục `dim=1`.
    * **Lý do kỹ thuật**: Khi thực tế sử dụng webcam, người dùng có thể làm cử chỉ sớm hay muộn vài mili-giây (ví dụ ngón cái chạm ngón trỏ diễn ra ở frame 10 hay frame 20). Phép tính trung bình toàn chuỗi giúp mô hình **bất biến với độ trễ thời gian (Temporal Shift Invariance)**, tăng độ bền vững và chống nhận diện sai lệch.
  * `logits = self.classifier(pooled)`: Trả về vector điểm số `logits` kích thước `(B, 4)`. Khi chạy thực tế, ta chỉ cần gọi `torch.softmax(logits)` để thu được phần trăm độ tin cậy của từng cử chỉ (0% – 100%).

---

### Đoạn 6: Hàm Lưu Trọng Số - `save_checkpoint` (Dòng 72 – 77)

```python
def save_checkpoint(model: nn.Module, save_path: str):
    """Lưu trọng số mô hình."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"[INFO] Saved model checkpoint to: {save_path}")
```

* **Đoạn code này để làm gì?**
  * Lưu lại toàn bộ các tham số (trọng số ma trận $W$ và bias $b$) mà mô hình đã học được vào một tệp trên đĩa cứng (file `.pth`).
* **Code này có chức năng gì?**
  * `os.makedirs(..., exist_ok=True)`: Tự động kiểm tra và tạo thư mục chứa (ví dụ thư mục `models/`) nếu thư mục này chưa tồn tại trên ổ cứng.
  * `torch.save(model.state_dict(), save_path)`: Chỉ lưu `state_dict` (từ điển chứa trọng số thực tế) thay vì lưu toàn bộ đối tượng Python. Đây là chuẩn thực hành tối ưu trong PyTorch giúp file nhẹ, tải nhanh và dễ bảo trì.

---

### Đoạn 7: Hàm Tải Trọng Số - `load_checkpoint` (Dòng 79 – 88)

```python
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
```

* **Đoạn code này để làm gì?**
  * Nạp lại trọng số từ tệp `.pth` vào mạng để phục vụ suy luận thời gian thực trong `app.py`.
* **Code này có chức năng gì?**
  * Kiểm tra tính sẵn sàng của file bằng `os.path.exists`. Nếu file chưa được train thì báo lỗi rõ ràng.
  * `map_location=device`: Đảm bảo nếu mô hình được huấn luyện trên GPU (CUDA) nhưng máy chạy ứng dụng chỉ có CPU, chương trình vẫn tự động nạp mượt mà mà không bị crash lỗi thiết bị.
  * `model.eval()` (**Rất quan trọng**): Chuyển mô hình sang chế độ đánh giá/suy luận. Khi gọi hàm này, các tầng `Dropout` và `BatchNorm1d` sẽ cố định trạng thái, không cập nhật thống kê, đảm bảo dự đoán nhất quán 100% qua webcam.

---

### Đoạn 8: Khối Kiểm Thử Kiến Trúc - Unit Test (Dòng 91 – 98)

```python
if __name__ == "__main__":
    # Test kích thước mạng với dữ liệu giả lập (dummy test)
    dummy_input = torch.randn(4, 30, 63)
    net = BiLSTMClassifier()
    out = net(dummy_input)
    print(f"[TEST] Input shape: {dummy_input.shape}")
    print(f"[TEST] Output logits shape: {out.shape} (Dự kiến: (4, {NUM_CLASSES}))")
```

* **Đoạn code này để làm gì?**
  * Dùng để kiểm tra độ tương thích kích thước (Shape Verification) khi lập trình viên chạy trực tiếp file bằng lệnh `python model.py`.
* **Code này có chức năng gì?**
  * Tạo một tensor giả lập gồm 4 mẫu (`batch_size=4`), mỗi mẫu dài 30 frame, mỗi frame có 63 đặc trưng.
  * Chạy thử qua mạng và in ra kích thước tensor đầu ra.
  * Kết quả mong đợi: `Output logits shape: torch.Size([4, 4])` $\rightarrow$ Xác nhận kiến trúc toán học hoàn toàn chính xác trước khi tích hợp vào hệ thống lớn.

---

## 📊 3. Bảng Tóm Tắt Kích Thước Tensor Qua Từng Tầng

| Tầng (Layer) | Tên lớp trong code | Tensor Đầu Vào | Tensor Đầu Ra | Ý nghĩa |
| :--- | :--- | :---: | :---: | :--- |
| **Input** | Dữ liệu MediaPipe | - | `(B, 30, 63)` | 30 frame, mỗi frame 21 điểm $(x,y,z)$ |
| **Bi-LSTM** | `self.lstm` | `(B, 30, 63)` | `(B, 30, 256)` | Học chuyển động 2 chiều tiến & lùi |
| **Pooling** | `torch.mean(dim=1)` | `(B, 30, 256)` | `(B, 256)` | Nén toàn chuỗi, bất biến thời gian |
| **Dense 1** | `nn.Linear(256, 64)` | `(B, 256)` | `(B, 64)` | Trích xuất đặc trưng cấp cao |
| **Norm & Act** | `BatchNorm1d` + `ReLU` | `(B, 64)` | `(B, 64)` | Chuẩn hóa và thêm tính phi tuyến |
| **Dense 2** | `nn.Linear(64, 4)` | `(B, 64)` | `(B, 4)` | Điểm số Logits cho 4 lớp cử chỉ |
