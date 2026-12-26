# Hệ Thống Giải Mã Mã Morse Qua Cử Chỉ Bàn Tay (MediaPipe + FSM)

Dự án nhận diện cử chỉ bàn tay qua Webcam thời gian thực bằng **MediaPipe Hands**, kết hợp mô hình **Máy trạng thái hữu hạn (Finite State Machine - FSM)** để nhập và giải mã các ký tự mã Morse (chuẩn quốc tế ITU: A-Z, 0-9) cùng giao diện HUD trực quan bằng **OpenCV**.

---

## 1. Kiến Trúc Hệ Thống & Máy Trạng Thái (FSM)

```mermaid
stateDiagram-v2
    [*] --> WAITING_FOR_HAND : Khởi động

    WAITING_FOR_HAND --> IDLE : Phát hiện bàn tay mở

    IDLE --> PINCH_DOT : Chụm Cái + Trỏ\n[Ghi nhận '.']
    PINCH_DOT --> IDLE : Mở bàn tay

    IDLE --> PINCH_DASH : Chụm Cái + Giữa\n[Ghi nhận '-']
    PINCH_DASH --> IDLE : Mở bàn tay

    IDLE --> FIST_DELETE : Nắm chặt tay (Fist)\n[Xóa ký hiệu/ký tự]
    FIST_DELETE --> IDLE : Mở bàn tay

    IDLE --> IDLE : Mở tay > 1.0s (Có Morse buffer)\n[Chốt chữ cái A-Z/0-9]
    IDLE --> IDLE : Mở tay > 2.5s (Hết Morse buffer)\n[Chèn dấu cách Space]

    IDLE --> WAITING_FOR_HAND : Mất dấu bàn tay
```

### Nguyên lý hoạt động của FSM:
1. **Chống kích hoạt lặp (Single-Action Lock):** Khi bạn chụm ngón tay hoặc nắm tay, FSM chỉ ghi nhận **1 lần duy nhất** khi chuyển trạng thái và khóa lại. Bạn cần mở bàn tay ra để trở về trạng thái `IDLE` trước khi có thể thực hiện cử chỉ tiếp theo.
2. **Khử nhiễu rung lắc (Temporal Debouncing):** Bộ lọc khung hình yêu cầu cử chỉ ổn định trong 3 khung hình liên tiếp để tránh kích hoạt nhầm do rung tay.
3. **Thước đo khoảng cách chuẩn hóa (Scale-Invariant):** Khoảng cách chụm ngón được chia cho khoảng cách từ Cổ tay (Wrist) đến Khớp ngón giữa (Middle MCP), giúp hệ thống hoạt động ổn định dù đưa tay gần hay xa camera.

---

## 2. Quy Ước Cử Chỉ & Bảng Phím Tắt

| Cử chỉ bàn tay | Hành động FSM | Mô tả |
| :--- | :--- | :--- |
| **Chụm ngón Cái + ngón Trỏ** | `PINCH_DOT` | Thêm dấu **Chấm (.)** vào bộ đệm |
| **Chụm ngón Cái + ngón Giữa** | `PINCH_DASH` | Thêm dấu **Gạch (-)** vào bộ đệm |
| **Nắm chặt bàn tay (Fist)** | `FIST_DELETE` | Xóa ký hiệu Morse gần nhất (hoặc chữ gần nhất nếu bộ đệm trống) |
| **Mở bàn tay giữ > 1.0 giây** | `LETTER_COMMIT` | Tự động dịch chuỗi Morse hiện tại thành chữ cái (A-Z, 0-9) |
| **Mở bàn tay giữ > 2.5 giây** | `WORD_SPACE` | Tự động chèn dấu cách ngăn cách từ |

### Phím tắt điều khiển:
- `C`: Xóa toàn bộ văn bản và bộ đệm Morse.
- `H`: Ẩn / Hiện bảng hướng dẫn cử chỉ trên màn hình.
- `ESC` hoặc `Q`: Thoát chương trình.

---

## 3. Cấu Trúc Mã Nguồn

```text
d:/Source Code Mã Morse/fsm/fsm/
├── morse_table.py     # Bảng tra cứu mã Morse chuẩn ITU & hàm giải mã
├── detector.py        # Nhận diện tay MediaPipe, chuẩn hóa tỉ lệ, lọc rung
├── morse_fsm.py       # Quản lý trạng thái FSM, bộ đệm ký hiệu và timeout
├── ui_renderer.py     # Vẽ giao diện HUD hiện đại, thanh đếm ngược, con trỏ
├── main.py            # Luồng chạy chính kết nối camera và các module
├── requirements.txt   # Danh sách thư viện cần thiết
└── README.md          # Tài liệu hướng dẫn chi tiết
```

---

## 4. Hướng Dẫn Cài Đặt & Chạy Chương Trình

### Bước 1: Cài đặt Python (nếu máy tính chưa có)
Nếu máy tính của bạn chưa có Python, bạn có thể cài nhanh Python 3.11 bằng lệnh PowerShell:
```powershell
winget install Python.Python.3.11
```
*(Sau khi cài đặt, hãy đóng và mở lại cửa sổ PowerShell/Terminal).*

### Bước 2: Cài đặt các thư viện cần thiết
Mở PowerShell tại thư mục `d:\Source Code Mã Morse\fsm\fsm`:
```powershell
pip install -r requirements.txt
```

### Bước 3: Khởi chạy ứng dụng

**Cách 1 (Nhanh nhất - Không lo lỗi PATH):**
Nhấp đúp chuột vào file [`run.bat`](file:///d:/Source%20Code%20M%C3%A3%20Morse/fsm/fsm/run.bat) hoặc gõ trong terminal:
```cmd
run.bat
```

**Cách 2: Chạy trực tiếp qua Python:**
```powershell
python main.py
```
*(Nếu gặp thông báo `Python was not found`, bạn chạy trực tiếp bằng đường dẫn: `& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" main.py`)*


---

## 5. Tinh Chỉnh & Khắc Phục Lỗi Thường Gặp

- **Khó nhận diện chụm ngón:**
  - Trong `detector.py`, bạn có thể điều chỉnh tham số `pinch_threshold_ratio` (mặc định là `0.32`). Nếu khó chụm ăn, hãy tăng lên `0.35` - `0.38`.
- **Thời gian chốt chữ nhanh hay chậm:**
  - Trong `main.py` hoặc `morse_fsm.py`, bạn có thể thay đổi `letter_timeout` (mặc định `1.0` giây) và `word_timeout` (mặc định `2.5` giây) theo tốc độ thao tác của bạn.
- **Không mở được webcam:**
  - Nếu máy tính có nhiều camera (hoặc dùng DroidCam/OBS Virtual Cam), đổi `camera_index = 0` thành `1` hoặc `2` trong `main.py`.
- **Ánh sáng:**
  - Nên ngồi trong phòng đủ sáng, nền phía sau bàn tay không quá rối mắt để MediaPipe theo dõi các khớp ngón tay tốt nhất.
