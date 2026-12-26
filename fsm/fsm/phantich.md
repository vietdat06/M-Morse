# Phân Tích Cấu Trúc Dự Án (Morse Hand Decoder)

Tài liệu này tóm tắt ngắn gọn cấu trúc thư mục, vai trò các tập tin và luồng vận hành của dự án giải mã mã Morse qua cử chỉ bàn tay (MediaPipe + FSM).

---

## 1. Cấu Trúc Thư Mục & Tệp Tin

```text
d:/Source Code Mã Morse/fsm/fsm/
├── detector.py              # Xử lý thị giác máy tính: nhận diện bàn tay & phân loại cử chỉ
├── hand_landmarker.task     # Tệp model nhị phân MediaPipe Hand Landmarker (21 keypoints)
├── main.py                  # Điểm khởi chạy chính: điều phối camera, FSM và UI
├── morse_fsm.py             # Bộ máy trạng thái hữu hạn (FSM) và bộ đệm ký hiệu Morse
├── morse_table.py           # Bảng tra cứu mã Morse chuẩn ITU & hàm giải mã
├── requirements.txt         # Danh mục thư viện phụ thuộc (OpenCV, MediaPipe, NumPy)
├── run.bat                  # Script chạy nhanh ứng dụng trên Windows (tự nhận Python)
├── ui_renderer.py           # Kết xuất giao diện HUD trực quan trên khung hình OpenCV
├── README.md                # Tài liệu hướng dẫn cài đặt và sử dụng chi tiết
└── __pycache__/             # Thư mục chứa mã bytecode (.pyc) do Python tự động sinh
```

---

## 2. Tóm Tắt Vai Trò Từng Thành Phần

| Tên tệp / Thư mục | Loại | Mô tả chức năng tóm tắt |
| :--- | :--- | :--- |
| [`main.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/fsm/fsm/main.py) | Python Script | **Bộ điều phối chính (Entry Point)**: Mở webcam (độ phân giải 720p), vòng lặp thời gian thực đọc khung hình, lấy cử chỉ từ detector, đẩy sang FSM cập nhật trạng thái và gọi renderer để hiển thị. |
| [`morse_fsm.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/fsm/fsm/morse_fsm.py) | Python Module | **Logic FSM (Trái tim hệ thống)**: Quản lý 5 trạng thái (`WAITING_FOR_HAND`, `IDLE`, `PINCH_DOT`, `PINCH_DASH`, `FIST_DELETE`). Khóa kích hoạt 1 lần (Single-Action Lock) và tự động chốt chữ cái / ngắt từ bằng bộ đếm timeout. |
| [`detector.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/fsm/fsm/detector.py) | Python Module | **Nhận diện cử chỉ (Computer Vision)**: Tích hợp Google MediaPipe Hands, trích xuất 21 khớp bàn tay, chuẩn hóa khoảng cách chụm ngón theo tỉ lệ bàn tay (Scale-Invariant) và lọc rung lắc qua 3 khung hình liên tiếp. |
| [`ui_renderer.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/fsm/fsm/ui_renderer.py) | Python Module | **Giao diện HUD (Graphics Rendering)**: Vẽ các thành phần giao diện trực tiếp lên khung hình: khung trạng thái FSM (State Pill), bộ đệm Morse, thanh đếm ngược tiến trình (Progress Bar), hộp kết quả văn bản kèm con trỏ nhấp nháy và bảng hướng dẫn. |
| [`morse_table.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/fsm/fsm/morse_table.py) | Python Module | **Bảng tra cứu ký tự (Dictionary & Decoder)**: Lưu bảng mã Morse chuẩn ITU (A–Z, 0–9) và hàm hỗ trợ dịch chuỗi ký hiệu sang ký tự (`decode_morse_sequence`, `get_prospective_char`). |
| [`hand_landmarker.task`](file:///d:/Source%20Code%20M%C3%A3%20Morse/fsm/fsm/hand_landmarker.task) | AI Model | **Mô hình học máy**: Tệp mô hình định dạng MediaPipe Tasks Bundle dùng để ước lượng tọa độ 3D của 21 khớp xương bàn tay. |
| [`run.bat`](file:///d:/Source%20Code%20M%C3%A3%20Morse/fsm/fsm/run.bat) | Batch Script | **Khởi chạy tiện lợi**: Script Windows hỗ trợ người dùng chạy ứng dụng chỉ bằng cách nhấp đúp, tự tìm kiếm `python` trong PATH hoặc Python 3.11 trong LocalAppData. |
| [`requirements.txt`](file:///d:/Source%20Code%20M%C3%A3%20Morse/fsm/fsm/requirements.txt) | Config | **Danh sách gói phụ thuộc**: `opencv-python`, `mediapipe`, `numpy`. |
| [`README.md`](file:///d:/Source%20Code%20M%C3%A3%20Morse/fsm/fsm/README.md) | Tài liệu | Hướng dẫn cài đặt môi trường, sơ đồ trạng thái Mermaid, bảng quy ước cử chỉ và xử lý sự cố. |
| `__pycache__/` | Thư mục hệ thống | Chứa các file bytecode đã biên dịch (`.pyc`) của Python để tối ưu thời gian khởi động các module. |

---

## 3. Luồng Hoạt Động (Data Flow)

```text
Webcam Frame
     │
     ▼
[detector.py] ──(Trích xuất 21 landmarks & phân loại cử chỉ: PINCH_DOT, PINCH_DASH, FIST, OPEN)
     │
     ▼
[morse_fsm.py] ──(FSM xử lý chuyển trạng thái, chống lặp lệnh, đếm ngược timeout)
     │   │
     │   └── [morse_table.py] (Tra cứu giải mã mã Morse -> Chữ cái/Số)
     ▼
[ui_renderer.py] ──(Vẽ HUD: Trạng thái, thanh tiến trình, chuỗi ký tự)
     │
     ▼
Màn hình OpenCV (Cửa sổ tương tác thời gian thực)
```

---

## 4. Điểm Nổi Bật Về Thiết Kế

1. **Module hóa chặt chẽ (Separation of Concerns):** Logic máy trạng thái (FSM), thị giác máy tính (Detector) và giao diện đồ họa (Renderer) tách biệt hoàn toàn, dễ bảo trì và mở rộng.
2. **Khả năng chịu lỗi cao:** Cơ chế khóa thao tác (Single-Action Lock) bắt buộc người dùng mở tay (`IDLE`) trước khi chụm tiếp, loại bỏ hoàn toàn hiện tượng nhảy ký tự lặp.
3. **Thân thiện với người dùng:** Tự động chốt chữ cái sau 1.0 giây và dấu cách sau 2.5 giây khi mở tay, không cần nút bấm vật lý.
