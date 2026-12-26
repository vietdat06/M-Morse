# Hệ Thống Nhận Diện Mã Morse Bằng Cử Chỉ Bàn Tay (MediaPipe + Bi-LSTM)

Hệ thống ứng dụng trí tuệ nhân tạo và thị giác máy tính nhận diện mã Morse theo thời gian thực từ webcam máy tính, kết hợp trích xuất đặc trưng khung xương bàn tay bằng **Google MediaPipe Hands** và mô hình mạng nơ-ron hồi quy hai chiều **Bidirectional LSTM (Bi-LSTM)** xây dựng trên **PyTorch**.

---

## 🖐️ 1. Quy Ước Cử Chỉ & Mã Morse

| Cử chỉ (Gesture) | Thao tác ngón tay | Hành động Morse | Ý nghĩa |
| :--- | :--- | :---: | :--- |
| **`dot`** | **Chạm ngón trỏ và ngón cái** (Pinch) | `.` (Chấm) | Thêm 1 dấu chấm `.` vào bộ đệm Morse |
| **`dash`** | **Chụm ngón cái và ngón giữa** | `_` (Gạch) | Thêm 1 dấu gạch `_` vào bộ đệm Morse |
| **`commit`** | **Xòe bàn tay** (5 ngón mở rộng) | **Xác nhận** | Dịch chuỗi Morse hiện tại thành chữ cái (A-Z, 0-9) |
| **`idle`** | **Bàn tay thả lỏng / Trạng thái nghỉ** | - | Trạng thái nghỉ / chờ để thực hiện ký hiệu kế tiếp |
| **`SPACE`** | **Nhấn phím Space trên bàn phím** | `' '` (Khoảng trắng) | Tạo dấu cách phân tách giữa các từ |

*Ví dụ minh họa cách gõ chữ `SOS`:*
- Gõ chữ **S** (`...`): Chạm ngón cái & trỏ (**Dot**) $\rightarrow$ Thả lỏng tay $\rightarrow$ Chạm ngón cái & trỏ $\rightarrow$ Thả lỏng tay $\rightarrow$ Chạm ngón cái & trỏ $\rightarrow$ **Xòe bàn tay** (**Xác nhận**) $\rightarrow$ Xuất hiện chữ `S`.
- Gõ chữ **O** (`---`): Chụm ngón cái & giữa (**Dash**) 3 lần (xen kẽ thả lỏng tay) $\rightarrow$ **Xòe bàn tay** (**Xác nhận**) $\rightarrow$ Xuất hiện chữ `O`.
- Gõ chữ **S** (`...`): Chạm ngón cái & trỏ (**Dot**) 3 lần (xen kẽ thả lỏng tay) $\rightarrow$ **Xòe bàn tay** (**Xác nhận**) $\rightarrow$ Xuất hiện chữ `S`.
- Nhấn phím **`[SPACE]`** trên bàn phím $\rightarrow$ Ngắt sang từ mới.

---

## 📁 2. Cấu Trúc Mã Nguồn

```
d:/Source Code Mã Morse/MediaPipe +Bi - LSTM/
├── config.py                 # File cấu hình tập trung (tham số mạng, nhãn, ngưỡng xác suất, đường dẫn)
├── morse_code.py             # Từ điển mã Morse chuẩn quốc tế và các hàm giải mã
├── utils.py                  # Module trích xuất MediaPipe, chuẩn hóa tọa độ và vẽ HUD đẹp mắt
├── model.py                  # Định nghĩa kiến trúc mạng PyTorch BiLSTMClassifier
├── generate_synthetic_data.py# Script sinh dữ liệu giả lập mẫu để chạy thử ngay
├── collect_data.py           # Công cụ thu thập mẫu cử chỉ thực tế qua Webcam
├── train.py                  # Huấn luyện mô hình Bi-LSTM, chia Stratified Train/Val, lưu checkpoint
├── app.py                    # Ứng dụng nhận diện thời gian thực với OpenCV HUD & State Machine
├── requirements.txt          # Danh sách thư viện cần thiết
└── README.md                 # Tài liệu hướng dẫn sử dụng
```

---

## 🚀 3. Hướng Dẫn Cài Đặt & Sử Dụng

### Bước 1: Cài đặt môi trường & thư viện
Mở Terminal/PowerShell tại thư mục dự án và chạy lệnh:
```bash
pip install -r requirements.txt
```

---

### Bước 2: Chuẩn bị dữ liệu huấn luyện

Bạn có **2 lựa chọn**:

#### Cách A: Chạy thử ngay với dữ liệu mẫu (Khuyến nghị cho lần chạy đầu)
Hệ thống có sẵn script sinh tập dữ liệu tọa độ hình học 5 lớp cử chỉ tự động:
```bash
python generate_synthetic_data.py
```
*Lệnh này sẽ tự động tạo các chuỗi mẫu trong thư mục `data/`.*

#### Cách B: Thu thập dữ liệu thực tế từ Webcam của bạn
Để có độ chính xác cao nhất phù hợp với góc quay và bàn tay cá nhân:
```bash
python collect_data.py
```
- **Hệ thống KHÔNG tự động ghi dữ liệu**: Bạn có thể căn chỉnh tay thoải mái trước camera.
- Nhấn **`[SPACE]`**: Hệ thống đếm ngược 1.5s để bạn ổn định cử chỉ, sau đó ghi chính xác 1 mẫu (30 frame).
- Nhấn **`[N]`**: Bỏ qua và chuyển sang cử chỉ tiếp theo.
- Nhấn **`[Q]`**: Lưu tiến độ và thoát chương trình bất cứ lúc nào.

---

### Bước 3: Huấn luyện mô hình Bi-LSTM
Sau khi đã có dữ liệu trong thư mục `data/`, khởi chạy quá trình huấn luyện:
```bash
python train.py
```
- Mô hình sẽ tự động chia 80% tập Train và 20% tập Validation.
- Áp dụng thuật toán tối ưu `AdamW` kèm `ReduceLROnPlateau`.
- Trọng số tốt nhất (đạt `Val Accuracy` cao nhất) sẽ được tự động lưu vào `models/morse_bilstm.pth`.
- Xuất bảng đánh giá chi tiết `Classification Report` và ma trận nhầm lẫn `Confusion Matrix`.

---

### Bước 4: Chạy ứng dụng nhận diện thời gian thực (Real-time App)
Khi file trọng số `models/morse_bilstm.pth` đã được tạo, khởi động ứng dụng:
```bash
python app.py
```

#### Các phím tắt trong ứng dụng:
- **`C`**: Xóa toàn bộ văn bản và xóa bộ đệm (Clear All).
- **`B`**: Xóa 1 ký tự gần nhất (Backspace).
- **`Q`** hoặc **`ESC`**: Thoát ứng dụng.

---

## 🧠 4. Điểm Nổi Bật Về Kỹ Thuật

1. **Chuẩn hóa tọa độ độc lập vị trí và khoảng cách (Translation & Scale Invariance)**:
   Tọa độ 21 điểm landmark từ MediaPipe được dịch chuyển về gốc cổ tay (Landmark 0) và co giãn theo kích thước bàn tay. Người dùng có thể đứng gần hoặc xa webcam, lệch sang trái hay phải mà độ chính xác vẫn ổn định.
2. **Bộ máy trạng thái chống rung (Debounce State Machine)**:
   Khi ngón tay giữ yên một cử chỉ, hệ thống chỉ kích hoạt đúng 1 lần khi chuyển dịch từ trạng thái nghỉ `idle` sang cử chỉ, đi kèm khoảng thời gian `cooldown` để ngăn chặn việc spam hàng loạt ký hiệu.
3. **Giao diện HUD (Head-Up Display) hiện đại**:
   Giao diện nền tối mờ kính (Dark Glassmorphism), thanh tiến trình xác suất (Confidence Bar), hiển thị bộ đệm Morse thời gian thực và xem trước ký tự sắp dịch.
