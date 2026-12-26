# Tài Liệu Chi Tiết Hệ Thống Hand Morse AI (YOLOv8 & ST-GCN Độc Lập)

Chào mừng bạn đến với tài liệu tiếng Việt đầy đủ của dự án **Hand Morse AI**. Tài liệu này được viết theo phong cách dễ hiểu cho sinh viên Công nghệ Phần mềm năm hai, giải thích rõ **cấu trúc code thực tế**, **từng tham số cấu hình**, **cách hoạt động của hai mô hình AI độc lập** và **cách tối ưu hiệu năng**.

---

## 1. Tổng Quan Dự Án

### Mục tiêu
Hệ thống nhận diện **3 cử chỉ bàn tay** qua webcam và chuyển thành **mã Morse**, sau đó giải mã thành chữ cái tiếng Anh và số:

| Cử chỉ bàn tay | Tên lớp trong code | Hành động Morse |
|---|---|---|
| Nắm tay | `fist` (class `0`) | Thêm dấu chấm (`.`) |
| Xòe 5 ngón tay | `palm` (class `1`) | Thêm dấu gạch (`-`) |
| Giơ OK | `ok` (class `2`) | Xác nhận giải mã chuỗi Morse hiện tại thành ký tự và thêm dấu cách (` `) |

### Nguyên tắc kiến trúc quan trọng
1. **Hai mô hình AI hoàn toàn độc lập**:
   - **YOLOv8** (`models/yolo_detector.py`): Phát hiện trực tiếp bàn tay bằng khung chữ nhật (Bounding Box) từ ảnh webcam.
   - **ST-GCN** (`models/stgcn_model.py` + `models/stgcn_inference.py`): Trích xuất 21 khớp xương bàn tay bằng MediaPipe Hands, gom thành chuỗi `T` frame liên tiếp rồi đưa qua mạng đồ thị không gian - thời gian.
2. **Không bao giờ chạy song song cả 2 mô hình**: Khi chọn YOLOv8, chỉ YOLOv8 được nạp và chạy. Khi chuyển sang ST-GCN, YOLOv8 bị dừng và giải phóng bộ nhớ hoàn toàn trước khi ST-GCN được khởi tạo.
3. **Dùng chung một `MorseEngine` và `GestureProcessor`**: Cả hai mô hình đều chỉ xuất ra tên cử chỉ (`'fist'`, `'palm'`, `'ok'` hoặc `None`) để đảm bảo so sánh công bằng tuyệt đối.
4. **Không dùng thời gian giữ tay để phân biệt `.` và `-`**: Bản thân cử chỉ quyết định tín hiệu (`fist` luôn là `.`, `palm` luôn là `-`). Giữ lì một cử chỉ không bị bắn lặp liên tục; bắt buộc nhả tay rồi mới kích hoạt lượt mới.

```text
Luồng A (YOLOv8):   Webcam -> YOLODetector -> GestureProcessor -> MorseEngine -> MorseDecoder -> Văn bản
Luồng B (ST-GCN):   Webcam -> MediaPipe (21 khớp) -> Buffer T frame -> ST-GCN -> GestureProcessor -> MorseEngine -> Văn bản
```

---

## 2. Cấu Trúc Thư Mục Dự Án

```text
yolo_morse_hand/
├── main.py                         # Điểm khởi chạy chính (chạy: python main.py)
├── requirements.txt                # Danh sách thư viện Python cần cài
├── README.md                       # Tài liệu tóm tắt tiếng Anh
├── README_VI.md                    # Tài liệu chi tiết tiếng Việt (file này)
│
├── config/
│   ├── __init__.py
│   ├── settings.py                 # Quản lý tập trung đường dẫn, CLASSES, MORSE_CODE_DICT, AppSettings
│   └── user_settings.json          # Tự tạo khi bạn lưu cài đặt trên GUI
│
├── engine/
│   ├── morse_decoder.py            # Tra cứu bảng mã Morse quốc tế ('.-' -> 'A')
│   ├── gesture_processor.py        # Máy trạng thái chống rung: majority voting, release lock, cooldown
│   └── morse_engine.py             # Áp dụng luật fist/palm/ok và phát âm thanh winsound bất đồng bộ
│
├── models/
│   ├── yolo_detector.py            # Wrapper YOLOv8n đã tối ưu (max_det=1, CUDA/FP16, warmup)
│   ├── landmark_extractor.py       # MediaPipe Hands trích xuất & chuẩn hóa 21 tọa độ (x, y, z)
│   ├── stgcn_model.py              # Kiến trúc mạng PyTorch HandSTGCN (ma trận kề 3 nhánh + S-GCN + T-GCN)
│   └── stgcn_inference.py          # Pipeline suy luận ST-GCN độc lập với bộ đệm chuỗi T frame
│
├── training/
│   ├── collect_data.py             # Công cụ quay dữ liệu landmark thật (.npz) từ webcam
│   ├── dataset.py                  # PyTorch Dataset, chia tập Train/Val/Test (70/15/15) & Augmentation
│   ├── train_stgcn.py              # Huấn luyện ST-GCN (AdamW, Cosine LR, Early Stopping, Confusion Matrix)
│   ├── evaluate.py                 # Đánh giá Accuracy, Precision, Recall, F1 cho YOLOv8 & ST-GCN
│   └── benchmark.py                # So sánh công bằng YOLOv8 (320/416/640) vs ST-GCN
│
├── gui/
│   ├── main_window.py              # Cửa sổ Dashboard PySide6 trung tâm
│   ├── camera_worker.py            # QThread + LatestFrameGrabber (chỉ giữ frame mới nhất)
│   ├── settings_dialog.py          # Hộp thoại chỉnh tham số trực tiếp từ GUI
│   └── widgets/stat_card.py        # Widget thẻ hiển thị FPS, Latency, Confidence, Gesture
│
├── utils/
│   ├── device.py                   # Tự phát hiện CUDA GPU / CPU và kiểm tra FP16
│   ├── logger.py                   # Ghi log ra console và outputs/logs/app.log
│   └── metrics.py                  # RollingTimer (trung bình trượt FPS) & hàm tính metrics
│
├── weights/
│   ├── yolo/                       # Chỗ chứa trọng số YOLO mới nếu bạn muốn copy sang
│   └── stgcn/
│       ├── hand_landmarker.task    # Model MediaPipe HandLandmarker (7.8 MB) dùng để trích xuất khớp
│       └── best_stgcn.pth          # Sẽ được tạo sau khi bạn chạy huấn luyện ST-GCN
│
├── data/landmarks/                 # Dữ liệu chuỗi landmark (.npz) do bạn thu thập cho ST-GCN
├── dataset/                        # Dataset ảnh & nhãn YOLO gốc (giữ nguyên)
├── runs/detect/hand_morse_model/weights/best.pt  # Trọng số YOLOv8n đã train sẵn (giữ nguyên)
└── outputs/
    ├── logs/                       # File log ứng dụng
    └── results/                    # Báo cáo JSON/Markdown & ảnh Confusion Matrix
```

---

## 3. Các Tham Số YOLOv8 (`config/settings.py` & `models/yolo_detector.py`)

| Tham số | Giá trị mặc định | Phạm vi gợi ý | Ý nghĩa & tác động thực tế |
|---|---:|---|---|
| `yolo_conf` | `0.55` | `0.40 – 0.75` | Ngưỡng tin cậy tối thiểu để chấp nhận Bounding Box. Giảm xuống `0.40` sẽ nhạy hơn trong phòng tối nhưng dễ nhận nhầm vật khác thành tay; tăng lên `0.70` giúp cực kỳ chắc chắn nhưng có thể bỏ sót khi tay nghiêng. |
| `yolo_imgsz` | `416` | `320`, `416`, `640` | Kích thước ảnh vuông trước khi đưa vào mạng YOLOv8. `320` chạy nhanh nhất trên CPU; `416` cân bằng tốc độ và độ chính xác; `640` khớp lúc huấn luyện, chính xác nhất nhưng chậm hơn rõ rệt trên CPU. |
| `yolo_max_det` | `1` | `1` | Số vật thể tối đa YOLO trả về mỗi frame. Vì mỗi lần chỉ dùng một bàn tay nên đặt `1` để giảm chi phí thuật toán lọc hộp trùng (NMS) và tránh nhiễu. |
| `yolo_half` | `True` | `True` / `False` | Bật tính toán **FP16** (16-bit float) khi có GPU NVIDIA CUDA giúp tăng tốc ~1.5x–2x. Khi máy chạy CPU, code tự động tắt FP16 để đảm bảo tương thích. |

**Ví dụ thực tế:** Nếu laptop không có card NVIDIA (chỉ chạy CPU) và muốn FPS cao hơn, hãy mở **SETTINGS** và hạ `imgsz` từ `416` xuống `320`.

---

## 4. Kiến Trúc Mạng ST-GCN (`models/stgcn_model.py`)

Hiểu đơn giản, thay vì nhìn cả bức ảnh pixel như YOLOv8, ST-GCN chỉ nhìn **bộ khung xương 21 khớp của bàn tay**:

1. **Đỉnh (Node, `V = 21`)**:
   - `0`: Cổ tay (`WRIST`)
   - `1–4`: Ngón cái (`THUMB`)
   - `5–8`: Ngón trỏ (`INDEX`)
   - `9–12`: Ngón giữa (`MIDDLE`)
   - `13–16`: Ngón áp út (`RING`)
   - `17–20`: Ngón út (`PINKY`)
2. **Cạnh không gian (`E_spatial`, trong `HAND_EDGES`)**:
   - Nối các đốt xương dọc từng ngón tay: `(0,1), (1,2), ..., (17,20)`.
   - Nối ngang các khớp gốc lòng bàn tay: `(5,9), (9,13), (13,17)`.
3. **Ma trận kề 3 nhánh `A ∈ R^(3 × 21 × 21)`**:
   - `A[0]`: Tự nối (mỗi khớp nhìn chính nó).
   - `A[1]`: Hướng vào trong (con → cha, về phía cổ tay).
   - `A[2]`: Hướng ra ngoài (cha → con, ra phía đầu ngón tay).
   - Được chuẩn hóa theo bậc cột (`_normalize_digraph`) để gradient ổn định và nhân với trọng số học được `edge_importance`.
4. **Chuẩn hóa tọa độ (`normalize_hand_landmarks`)**:
   - Trừ tọa độ cổ tay (`index 0`) để gốc luôn nằm ở `(0, 0, 0)`.
   - Chia cho khoảng cách từ cổ tay `0` đến khớp ngón giữa `9` để mô hình không bị ảnh hưởng khi bạn đưa tay gần hoặc xa camera.
5. **Khối ST-GCN (`STGCNBlock`)**:
   - **S-GCN (`SpatialGraphConv`)**: học hình dáng bàn tay giữa 21 khớp trong cùng một frame.
   - **T-GCN (`Conv2d kernel=(5, 1)`)**: học cách các khớp chuyển động qua `T` frame liên tiếp.
   - Kết nối tắt (**Residual**) + **BatchNorm** + **Dropout** + **ReLU**.
6. **Luồng kênh của mạng `HandSTGCN`**:
   - `(N, 3, T, 21)` → `data_bn` → `64` → `64` → `128 (stride=2)` → `256 (stride=2)` → **Global Average Pooling** → **Dropout** → **Linear(256 → 3)** → **Softmax**.

---

## 5. Các Tham Số Huấn Luyện ST-GCN (`training/train_stgcn.py`)

| Tham số | Mặc định | Ý nghĩa & cách điều chỉnh |
|---|---:|---|
| `seq_len` (`T`) | `24` | Số frame liên tiếp trong 1 mẫu. `16` phản hồi rất nhanh; `24` cân bằng; `32` mượt hơn nhưng cần giữ cử chỉ lâu hơn chút. |
| `epochs` | `60` | Số lượt mạng học qua toàn bộ tập Train. |
| `batch_size` | `16` | Số mẫu gom lại cho 1 bước cập nhật trọng số. Nếu dữ liệu ít (`< 40` mẫu), có thể giảm xuống `8`. |
| `learning_rate` | `1e-3` | Tốc độ học cho bộ tối ưu **AdamW**. Giảm về `5e-4` nếu thấy `val_loss` dao động mạnh. |
| `weight_decay` | `1e-4` | Điều chuẩn L2 giúp hạn chế học vẹt (overfitting). |
| `patience` | `12` | Số epoch tối đa chấp nhận `val_loss` không giảm trước khi **Early Stopping** tự dừng. |
| `base_channels` | `64` | Độ rộng cơ sở của mạng (`64 -> 128 -> 256`). Tăng lên giúp mạng lớn hơn nhưng chậm hơn. |
| `temporal_kernel` | `5` | Kích thước cửa sổ tích chập thời gian (số frame lân cận mỗi lớp nhìn thấy). |
| `dropout` | `0.25` | Tỷ lệ tắt ngẫu nhiên nơ-ron khi train để tránh overfitting. |

Hàm mất mát sử dụng: **`CrossEntropyLoss`**. Lịch giảm tốc độ học: **`CosineAnnealingLR`**.
Dữ liệu được chia theo tầng (stratified split): **70% Train / 15% Validation / 15% Held-out Test**.

---

## 6. Tham Số Suy Luận Thời Gian Thực

- **FPS (Frames Per Second)**: Số khung hình hệ thống xử lý xong mỗi giây (trung bình trượt 25 frame gần nhất bằng `RollingTimer`).
- **Inference time (ms)**:
  - Với YOLOv8: thời gian mô hình chạy dự đoán trên ảnh.
  - Với ST-GCN: hiển thị dạng **`MediaPipe ms + ST-GCN ms`** để bạn thấy rõ bước nào tốn thời gian nhất.
- **Total Latency (ms)**: Tổng thời gian từ lúc lấy frame đến lúc xong cả xử lý hậu kỳ và cập nhật `MorseEngine`.
- **Confidence**: Điểm tin cậy (YOLO box confidence hoặc xác suất Softmax của ST-GCN).
- `stgcn_conf` (mặc định `0.60`): Ngưỡng xác suất tối thiểu để ST-GCN chốt cử chỉ; thấp hơn sẽ bỏ qua.
- `stgcn_min_valid_ratio` (mặc định `0.50`): Ít nhất 50% số frame trong bộ đệm `T` phải nhìn thấy bàn tay hợp lệ thì mới cho phép ST-GCN phân loại.

---

## 7. Cách Hoạt Động Của Shared Morse Engine (`engine/`)

1. **`GestureProcessor`** nhận nhãn thô từ mô hình đang chạy và áp dụng 3 lớp bảo vệ:
   - **`smoothing_window` (mặc định `5`) & `smoothing_min_votes` (mặc định `3`)**: Bầu chọn đa số trên 5 frame gần nhất. Cần tối thiểu 3/5 frame đồng thuận mới xem là cử chỉ thật.
   - **Khóa sườn lên (Edge-trigger + `release_frames = 4`)**: Khi kích hoạt xong 1 dấu `.` / `-` / `OK`, cử chỉ đó bị khóa lại. Bạn **phải nhả tay** ít nhất 4 frame liên tiếp không còn cử chỉ (hoặc chuyển sang cử chỉ khác ổn định) mới có thể bấm tiếp.
   - **`cooldown_sec` (mặc định `0.35s`)**: Thời gian nghỉ ngắn sau mỗi lần kích hoạt để tránh rung tay gây double-input.
2. **`MorseEngine`**:
   - Nhận sự kiện đã chốt (`fist` / `palm` / `ok`).
   - `fist` → thêm `.` + bíp 900Hz ngắn (120ms).
   - `palm` → thêm `-` + bíp 900Hz dài (320ms).
   - `ok` → giải mã `morse_buffer` qua `MorseDecoder`, nối vào `decoded_sentence` kèm dấu cách `' '`, rồi xóa `morse_buffer`. Nếu `morse_buffer` rỗng thì thêm dấu cách nếu cần.

---

## 8. Hướng Dẫn Sử Dụng Giao Diện GUI (`python main.py`)

1. Khởi chạy:
   ```bash
   python main.py
   ```
2. **Chọn mô hình**: Ở khung *Chọn Mô Hình AI*, chọn `YOLOv8 Mode` hoặc `ST-GCN Mode` rồi bấm **`SWITCH MODEL`**. Banner góc trên bên phải sẽ đổi màu rõ rệt (`ACTIVE: YOLOv8` xanh dương / `ACTIVE: ST-GCN` tím).
3. **`START` / `STOP`**: Bắt đầu hoặc dừng webcam và tự động giải phóng camera + tài nguyên mô hình.
4. **`RESET` / `CLEAR TEXT`**: Xóa chuỗi dot/dash đang nhập hoặc xóa toàn bộ văn bản đã giải mã.
5. **`SETTINGS`**: Mở hộp thoại chỉnh `device`, độ phân giải camera, `yolo_conf`, `yolo_imgsz`, `yolo_half`, `stgcn_seq_len`, `stgcn_conf`, `smoothing_window`, `smoothing_min_votes`, `release_frames`, `cooldown_sec` và bật/tắt âm thanh.
6. **`DATA COLLECTION`**: Mở cửa sổ thu thập dữ liệu landmark thật cho ST-GCN:
   - Phím `1` / `2` / `3`: đổi lớp `fist` / `palm` / `ok`.
   - Phím `SPACE`: quay 1 mẫu (`T` frame).
   - Phím `R`: bật/tắt quay tự động liên tục.
   - Phím `Q`: lưu và thoát.
   - *Khuyến nghị*: Thu thập **40–60 mẫu mỗi lớp** ở nhiều góc độ và khoảng cách tay khác nhau.
7. **`TRAIN ST-GCN`**: Chạy huấn luyện nền (không làm đơ GUI), tự lưu mô hình tốt nhất vào `weights/stgcn/best_stgcn.pth` và xuất báo cáo + ảnh Confusion Matrix vào `outputs/results/`.
8. **`BENCHMARK`**: Đo hiệu năng thực tế của cả YOLOv8 (`imgsz=320/416/640`) và ST-GCN (tách rõ thời gian MediaPipe vs forward pass), xuất `outputs/results/benchmark_report.json` và `outputs/results/benchmark_summary.md`.

---

## 9. Tối Ưu Hóa Hiệu Năng

- **CPU vs GPU (CUDA)**: `utils/device.py` tự kiểm tra `torch.cuda.is_available()`. Máy không có GPU rời hoặc cài PyTorch bản CPU sẽ tự chạy CPU an toàn.
- **FP16 (Half Precision)**: Khi có GPU NVIDIA hỗ trợ CUDA, `yolo_half=True` giúp tăng tốc YOLOv8 mà hầu như không giảm độ chính xác.
- **Threading & Latest Frame Buffering**: `LatestFrameGrabber` trong `gui/camera_worker.py` đọc camera ở luồng riêng và **chỉ giữ duy nhất frame mới nhất**, bỏ qua frame cũ tồn đọng trong buffer để giảm độ trễ.
- **ONNX (mở rộng tương lai)**: Nếu muốn tăng tốc thêm trên CPU Intel/AMD, có thể export YOLOv8 (`yolo export model=best.pt format=onnx imgsz=416`) hoặc ST-GCN (`torch.onnx.export`).

---

## 10. Xử Lý Sự Cố Thường Gặp (Troubleshooting)

1. **`ModuleNotFoundError: No module named 'PySide6'` hoặc `'mediapipe'`**:
   - Chạy: `pip install -r requirements.txt`
2. **Không mở được webcam**:
   - Kiểm tra xem Zoom/Teams/Browser có đang dùng webcam không, hoặc đổi `Camera Index` (`0` → `1`) trong **SETTINGS**.
3. **Chọn ST-GCN báo chưa tìm thấy `weights/stgcn/best_stgcn.pth`**:
   - Đây là hành vi đúng vì hệ thống **không tạo trọng số giả**. Hãy bấm **`DATA COLLECTION`** quay dữ liệu thật cho 3 lớp (`fist`, `palm`, `ok`), sau đó bấm **`TRAIN ST-GCN`**.
4. **MediaPipe báo thiếu `hand_landmarker.task`**:
   - Đảm bảo file tồn tại tại `weights/stgcn/hand_landmarker.task` (đã được tải sẵn khi thiết lập dự án).
5. **FPS thấp trên CPU khi dùng YOLOv8**:
   - Mở **SETTINGS**, đổi `yolo_imgsz` từ `640` hoặc `416` xuống `320` và hạ độ phân giải webcam xuống `640x480`.
6. **Không nghe tiếng bíp Morse**:
   - Kiểm tra tùy chọn *Bật âm thanh phản hồi mã Morse* trong **SETTINGS**. Tính năng dùng `winsound` gốc trên Windows.

---

## 11. Gợi Ý Cấu Hình Khởi Đầu Thực Tế

- **Máy laptop chỉ có CPU (ưu tiên mượt)**:
  - `device = "auto"`, `camera_width = 640`, `camera_height = 480`
  - `yolo_imgsz = 320`, `yolo_conf = 0.55`, `stgcn_seq_len = 16`
  - `smoothing_window = 5`, `smoothing_min_votes = 3`, `release_frames = 4`, `cooldown_sec = 0.35`
- **Máy có GPU NVIDIA (ưu tiên độ chính xác cao)**:
  - `device = "auto"`, `yolo_half = True`, `yolo_imgsz = 640`, `yolo_conf = 0.55`
  - `stgcn_seq_len = 24` hoặc `32`
  - `camera_width = 1280`, `camera_height = 720`
