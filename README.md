# Hệ Thống Nhận Diện Mã Morse Qua Cử Chỉ Bàn Tay

Dự án tổng hợp **3 mô hình nhận diện mã Morse qua webcam theo thời gian thực** (chuẩn mã Morse quốc tế A–Z, 0–9), được tích hợp chung vào một file khởi chạy duy nhất **`run.bat`**.

- **[1] MediaPipe + FSM**: Trích xuất 21 khớp tay bằng MediaPipe kết hợp máy trạng thái hữu hạn (Finite State Machine).
- **[2] MediaPipe + Bi-LSTM**: Trích xuất chuỗi 30 khung hình landmark kết hợp mạng nơ-ron hồi quy hai chiều PyTorch Bi-LSTM và luật hình học.
- **[3] YOLOv8**: Phát hiện cử chỉ bàn tay trực tiếp từ ảnh bằng bounding box (YOLOv8n) trên giao diện Desktop PySide6.

---

## 1. Yêu Cầu Hệ Thống

- Hệ điều hành: **Windows 10/11 (64-bit)**.
- Thiết bị: **Webcam** hoạt động bình thường.
- Mạng: **Cần kết nối Internet ở lần chạy đầu tiên** để tự động cài đặt môi trường Python và thư viện (các lần sau chạy offline bình thường).
- Không cần cài trước Python hay thư viện thủ công.

---

## 2. Hướng Dẫn Cài Đặt & Chạy Chương Trình

1. Tải mã nguồn về máy (`git clone <link-repo>` hoặc **Code → Download ZIP** rồi giải nén).
2. Nhấp đúp chuột vào file **`run.bat`** ở thư mục gốc.
   - Nếu Windows hiện cảnh báo SmartScreen (_Windows protected your PC_), chọn **`More info → Run anyway`**.
3. **Ở lần chạy đầu tiên** (khoảng 1–5 phút tùy tốc độ mạng), chương trình sẽ tự động:
   - Tìm Python `3.10–3.12` (64-bit) trên máy để tạo `.venv\`, hoặc tự tải **Python 3.11.9 Portable** vào `.python_portable\` nếu máy chưa có Python tương thích.
   - Cài đặt PyTorch/TorchVision (bản CPU) và toàn bộ thư viện trong `requirements_all.txt`.
   - Tự đồng bộ đường dẫn dữ liệu YOLOv8 theo vị trí thư mục trên máy hiện tại (và tự tạo ổ đĩa ASCII tạm bằng `subst` nếu đường dẫn chứa dấu tiếng Việt).
4. Khi menu hiện ra, nhập số để chọn mô hình:
   - `1` — **MediaPipe + FSM**
   - `2` — **MediaPipe + Bi-LSTM**
   - `3` — **YOLOv8**
   - `0` — **Thoát** _(nên thoát bằng phím `0` để chương trình tự gỡ ổ đĩa tạm nếu có)_

Sau khi đóng cửa sổ của một mô hình, nhấn phím bất kỳ trong cửa sổ terminal để quay lại menu chọn mô hình khác. Từ **lần chạy thứ 2 trở đi**, `run.bat` sẽ vào thẳng menu mà không cài lại thư viện.

---

## 3. Quy Ước Cử Chỉ & Phím Tắt Của 3 Mô Hình

> Lưu ý: Mỗi mô hình giữ nguyên thiết kế riêng nên quy ước cử chỉ khác nhau.

| Hành động              | [1] MediaPipe + FSM       | [2] MediaPipe + Bi-LSTM   | [3] YOLOv8 (Dashboard)     |
| :--------------------- | :------------------------ | :------------------------ | :------------------------- |
| **Dấu chấm (`.`)**     | Chụm ngón Cái + ngón Trỏ  | Chụm ngón Cái + ngón Trỏ  | Nắm chặt bàn tay (`fist`)  |
| **Dấu gạch (`-`)**     | Chụm ngón Cái + ngón Giữa | Chụm ngón Cái + ngón Giữa | Xòe 5 ngón tay (`palm`)    |
| **Chốt / dịch ký tự**  | Mở tay giữ `> 1.0` giây   | Xòe bàn tay (`commit`)    | Giơ ký hiệu `OK` (`ok`)    |
| **Dấu cách (`Space`)** | Mở tay giữ `> 2.5` giây   | Nhấn phím `SPACE`         | Giơ `OK` khi bộ đệm trống  |
| **Xóa (Backspace)**    | Nắm chặt bàn tay (Fist)   | Nhấn phím `B`             | Nút `RESET` / `CLEAR TEXT` |

### Phím tắt & điều khiển nhanh

- **[1] MediaPipe + FSM**: `C` xóa toàn bộ | `H` ẩn/hiện bảng hướng dẫn | `Q` hoặc `ESC` thoát.
- **[2] MediaPipe + Bi-LSTM**: `SPACE` thêm khoảng trắng | `B` xóa 1 ký tự | `C` xóa toàn bộ | `+` / `-` chỉnh ngưỡng tin cậy | `Q` hoặc `ESC` thoát.
- **[3] YOLOv8**: điều khiển trực tiếp qua các nút `START`, `STOP`, `RESET`, `CLEAR TEXT`, `SETTINGS`, `BENCHMARK` trên giao diện PySide6.

---

## 4. Cấu Trúc Thư Mục

```text
.
├── run.bat                      # Menu khởi chạy chung cho cả 3 mô hình
├── setup_env.ps1                # Tự thiết lập môi trường Python & đồng bộ đường dẫn
├── requirements_all.txt         # Danh sách thư viện tương thích dùng chung
├── fsm/
│   └── fsm/                     # Mô hình 1: MediaPipe + FSM (gồm hand_landmarker.task)
├── MediaPipe +Bi - LSTM/        # Mô hình 2: MediaPipe + Bi-LSTM (gồm models/morse_bilstm.pth)
└── yolo_morse_hand/
    └── yolo_morse_hand/         # Mô hình 3: YOLOv8 (gồm best.pt & giao diện PySide6)
```

> Lưu ý: Thư mục `yolo_morse_hand` có chứa sẵn mã nguồn ST-GCN thử nghiệm, nhưng hiện chưa huấn luyện trọng số nên `run.bat` mở Dashboard ở chế độ chỉ chạy **YOLOv8** (`--yolo-only`).

---

## 5. Khắc Phục Sự Cố Thường Gặp

- **Lỗi thiếu `vcruntime140.dll` / DLL khi nạp PyTorch hoặc OpenCV**: Cài đặt **Microsoft Visual C++ Redistributable (x64)** tại https://aka.ms/vs/17/release/vc_redist.x64.exe rồi chạy lại `run.bat`.
- **Không mở được webcam**: Đóng các ứng dụng đang chiếm camera (Zoom, Teams, trình duyệt, ...) hoặc đổi `camera_index` (`0` → `1`) trong phần `SETTINGS` / file cấu hình.
- **Lần đầu chạy `run.bat` bị lỗi mạng khi cài thư viện**: Kiểm tra kết nối Internet và chạy lại `run.bat`; script sẽ tự động cài bổ sung phần còn thiếu.
- **Nhận diện chưa ổn định**: Đảm bảo phòng đủ sáng, nền phía sau bàn tay gọn, đưa tay rõ vào giữa khung hình.
- **Còn ổ đĩa ảo tạm sau khi tắt cửa sổ terminal bằng nút `X`**: Mở lại `run.bat` rồi bấm `0` để tự động gỡ ổ đĩa tạm.

---

## 6. Thông Tin Nhóm / Tác Giả

- **Sinh viên thực hiện**: `Trần Viết Đạt / Hoàng Minh Cường / Nguyễn Công Đoàn`
- **Giảng viên hướng dẫn**: `TS. Lương Thị Hồng Lan`
- **Môn học**: `Trí Tuệ Nhân Tạo`
