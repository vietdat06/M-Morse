# BÁO CÁO PHÂN TÍCH THUẬT TOÁN HỆ THỐNG
## Nhận Diện Mã Morse Bằng Cử Chỉ Bàn Tay (MediaPipe + Bi-LSTM)

---

## 📌 1. Tổng Quan Kiến Trúc & Sơ Đồ Luồng (Pipeline)

Hệ thống kết hợp **Thị giác máy tính**, **Hình học giải phẫu**, **Học sâu chuỗi thời gian (Bi-LSTM)** và **Máy trạng thái hữu hạn (FSM)** tạo thành một luồng xử lý thời gian thực khép kín:

```
[Webcam Frame: 1280x720 RGB]
          │
          ▼
[MediaPipe Hands: BlazePalm Detector + Hand Landmark Regression]
          │ Output: 21 điểm 3D (x, y, z)
          ▼
[Chuẩn hóa không gian: Translation & Scale Invariance] ──► Vector 63 chiều
          │
          ├───► [Sliding Window: 30 Frames] ──► [Bi-LSTM Classifier] ──┐ (Biểu quyết kết hợp)
          └───► [Thuật toán hình học 3D Rule-based] ───────────────────┴──► [Hybrid Decision]
                                                                                   │
                                                                                   ▼
                                                                           [Bộ máy FSM Debounce]
                                                                                   │
                                                                   ┌───────────────┴───────────────┐
                                                                   ▼                               ▼
                                                        [Ký hiệu Dot / Dash]              [Commit (Xòe tay)]
                                                                   │                               │
                                                                   ▼                               ▼
                                                        [Ghi vào morse_buffer]           [Giải mã -> Chữ cái]
                                                                   │                               │
                                                                   └───────────────┬───────────────┘
                                                                                   ▼
                                                                     [HUD Glassmorphism + Audio]
```

### Các module chính trong mã nguồn:
- [`config.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/config.py): Siêu tham số tập trung (Labels, Sequence Length = 30, Threshold = 0.65, Cooldown = 12).
- [`utils.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/utils.py): Tiền xử lý tọa độ, trích xuất đặc trưng, giải thuật hình học 3D, giao diện HUD.
- [`model.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/model.py): Kiến trúc mạng PyTorch [`BiLSTMClassifier`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/model.py#L78-L177).
- [`train.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/train.py): Huấn luyện với Stratified Split, AdamW, ReduceLROnPlateau.
- [`generate_synthetic_data.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/generate_synthetic_data.py): Thuật toán sinh dữ liệu giả lập mô phỏng tọa độ ngẫu nhiên.
- [`collect_data.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/collect_data.py): Thu thập mẫu thực tế qua webcam có đếm ngược.
- [`morse_code.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/morse_code.py): Bảng băm tra cứu và giải mã chuỗi Morse.
- [`app.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/app.py): Ứng dụng suy luận thời gian thực với FSM Debouncing và âm thanh phi chặn.

---

## 🖐️ 2. Thuật Toán Thị Giác Máy Tính: MediaPipe Hands

Triển khai tại [`utils.py: create_hand_detector`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/utils.py#L23-L30) gồm 2 giai đoạn nối tiếp:

1. **BlazePalm Detector**:
   - Sử dụng Single-Shot Detector (SSD) tối ưu cho thiết bị biên để nhận diện vùng bao lòng bàn tay (Palm Bounding Box).
   - *Lý do*: Lòng bàn tay là vật thể ít biến dạng (rigid) hơn ngón tay linh hoạt.
2. **Hand Landmark Regression**:
   - Nhận ROI lòng bàn tay ($256 \times 256$), hồi quy tọa độ 3D của 21 điểm mốc: $\mathbf{P}_i = (x_i, y_i, z_i), i \in [0, 20]$.
   - $x_i, y_i \in [0, 1]$ (tọa độ ảnh), $z_i$ (chiều sâu tương đối so với cổ tay).
3. **Cơ chế Tracking vs Detection**:
   - Detector chỉ chạy ở frame đầu hoặc khi độ tin cậy rơi xuống dưới `min_tracking_confidence = 0.6`.
   - Các frame tiếp theo chỉ chạy Landmark Tracker trên ROI ước lượng, giúp hệ thống đạt tốc độ cao (**30 – 60 FPS** trên CPU).

---

## 📐 3. Thuật Toán Chuẩn Hóa Không Gian Tọa Độ (Spatial Normalization)

Cài đặt tại hàm [`utils.py: normalize_landmarks`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/utils.py#L47-L68) nhằm triệt tiêu sự phụ thuộc vào vị trí và khoảng cách tới camera:

1. **Tịnh tiến gốc tọa độ (Translation Invariance)**:
   - Dịch toàn bộ 21 điểm về hệ quy chiếu lấy cổ tay (Landmark 0) làm gốc $(0, 0, 0)$:
     $$\mathbf{P}'_i = \mathbf{P}_i - \mathbf{P}_0, \quad \forall i \in \{0, \dots, 20\}$$
2. **Co giãn tỉ lệ (Scale Invariance)**:
   - Tính khoảng cách giải phẫu từ cổ tay tới khớp gốc ngón giữa (Landmark 9 - Middle MCP):
     $$s = \|\mathbf{P}'_9\|_2 = \sqrt{(x'_9)^2 + (y'_9)^2 + (z'_9)^2}$$
   - Chuẩn hóa co giãn toàn bộ điểm: $\mathbf{P}''_i = \frac{\mathbf{P}'_i}{s + 10^{-6}}$.
3. **Vector hóa đặc trưng (Flattening)**:
   - Duỗi phẳng ma trận $\mathbb{R}^{21 \times 3}$ thành vector 63 chiều: $\mathbf{x}_t \in \mathbb{R}^{63}$. Chuỗi 30 frame tạo thành tensor $\mathbf{X} \in \mathbb{R}^{30 \times 63}$.

---

## 🔍 4. Thuật Toán Phân Tích Hình Học Giải Phẫu 3D (Rule-Based Heuristics)

Cài đặt tại [`utils.py: detect_hand_gesture_rules`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/utils.py#L83-L150), đóng vai trò chốt chặn an toàn (Safety Guard):

1. **Tính khoảng cách tương đối**:
   - $d_{\text{ti}} = \frac{\|\mathbf{P}_4 - \mathbf{P}_8\|_2}{s}$ (Ngón cái - Ngón trỏ).
   - $d_{\text{tm}} = \frac{\|\mathbf{P}_4 - \mathbf{P}_{12}\|_2}{s}$ (Ngón cái - Ngón giữa).
2. **Kiểm tra độ duỗi ngón tay (Finger Extension Check)**:
   - Ngón tay duỗi nếu khoảng cách từ đầu ngón tới cổ tay lớn hơn từ khớp PIP tới cổ tay:
     $$\|\mathbf{P}_{\text{tip}} - \mathbf{P}_0\|_2 > \|\mathbf{P}_{\text{pip}} - \mathbf{P}_0\|_2$$
   - Đếm số ngón bị gập $N_{\text{curled}}$ trên 4 ngón dài (trỏ, giữa, áp út, út).
3. **Cây quyết định cử chỉ**:
   - **`commit` (Xòe bàn tay)**: $N_{\text{curled}} = 0$ VÀ $d_{\text{ti}} > 0.38$ VÀ $d_{\text{tm}} > 0.38$.
   - **`idle` (Nghỉ/Nắm tay)**: $N_{\text{curled}} \ge 3$.
   - **`dot` (Pinch ngón cái & trỏ)**: $d_{\text{ti}} < 0.32$ VÀ $d_{\text{ti}} < 0.80 \cdot d_{\text{tm}}$.
   - **`dash` (Chụm ngón cái & giữa)**: $d_{\text{tm}} < 0.32$ VÀ $d_{\text{tm}} < 0.80 \cdot d_{\text{ti}}$.

---

## 🎲 5. Thuật Toán Sinh Dữ Liệu Giả Lập (Domain Randomization)

Triển khai tại [`generate_synthetic_data.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/generate_synthetic_data.py) cho phép thử nghiệm tức thì mà chưa cần quay webcam:

1. **Tư thế giải phẫu cơ sở $\mathbf{P}_{\text{base}} \in \mathbb{R}^{21 \times 3}$**: Thiết lập tọa độ mỏ neo chuẩn xác của 4 cử chỉ.
2. **Mô hình hóa nhiễu đa tầng**:
   - Nhiễu dịch chuyển toàn bàn tay: $\mathbf{\Delta}_{\text{hand}} \sim \mathcal{N}(\mathbf{0}, 0.03^2 \mathbf{I})$.
   - Nhiễu vi mô từng khung hình: $\mathbf{\Delta}_{\text{frame}}(t) \sim \mathcal{N}(\mathbf{0}, 0.008^2 \mathbf{I}), t \in [1, 30]$ (mô phỏng rung cơ học tự nhiên).
3. **Tổng hợp**: $\mathbf{P}(t) = \mathbf{P}_{\text{base}} + \mathbf{\Delta}_{\text{hand}} + \mathbf{\Delta}_{\text{frame}}(t)$, sau đó chuẩn hóa và xuất ra file `.npy`.

---

## 🧠 6. Thuật Toán Học Sâu: Mạng Bi-LSTM (Bidirectional LSTM Classifier)

Định nghĩa tại lớp [`BiLSTMClassifier`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/model.py#L78-L177) trong [`model.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/model.py):

### 6.1. Cơ chế 2 chiều & Xếp chồng (Stacked Bi-LSTM)
- Input: $\mathbf{X} \in \mathbb{R}^{B \times 30 \times 63}$.
- Xếp chồng 2 tầng (`num_layers=2`, `hidden_size=128`, `dropout=0.3`).
- Tại mỗi frame $t$, ghép nối vector ẩn 2 chiều:
  $$\mathbf{h}_t = \left[ \overrightarrow{\mathbf{h}}_t \,\|\, \overleftarrow{\mathbf{h}}_t \right] \in \mathbb{R}^{256}$$
  Giúp mô hình học trọn vẹn ngữ cảnh cả khi ngón tay bắt đầu tiếp xúc và khi tách rời nhau.

### 6.2. Global Average Pooling (GAP) theo chiều thời gian
$$\mathbf{h}_{\text{pooled}} = \frac{1}{30} \sum_{t=1}^{30} \mathbf{h}_t \in \mathbb{R}^{256}$$
- **Ý nghĩa**: Đem lại **tính bất biến dịch thời (Temporal Shift Invariance)**. Cử chỉ xảy ra ở frame thứ 5 hay 20 thì đặc trưng nén toàn cục vẫn được bảo toàn.

### 6.3. Tầng phân loại (Dense Classifier)
$$\mathbf{z} = \mathbf{W}_2 \cdot \text{Dropout}\left(\text{ReLU}\left(\text{BatchNorm1d}\left(\mathbf{W}_1 \mathbf{h}_{\text{pooled}} + \mathbf{b}_1\right)\right)\right) + \mathbf{b}_2 \in \mathbb{R}^4$$
- Biến đổi chiều: $256 \xrightarrow{\text{Linear}} 64 \xrightarrow{\text{BatchNorm1d + ReLU}} 64 \xrightarrow{\text{Dropout(0.3)}} 64 \xrightarrow{\text{Linear}} 4$ (Logits).
- Xác suất: $P(\text{class} = k) = \text{Softmax}(\mathbf{z})_k$.

---

## ⚙️ 7. Thuật Toán Tối Ưu Hóa & Huấn Luyện (Training Strategy)

Triển khai tại [`train.py: train_model`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/train.py#L90-L214):

1. **Stratified Split**: Chia 80% Train / 20% Val bảo toàn cân bằng tỷ lệ mẫu giữa các lớp cử chỉ.
2. **Online Data Augmentation**: Thêm nhiễu Gaussian $\mathcal{N}(0, 0.015^2)$ vào tensor chuỗi mỗi khi nạp mini-batch tập Train.
3. **Cross-Entropy Loss**: $\mathcal{L} = -\sum_{k=1}^4 y_k \log(\hat{y}_k)$.
4. **Tối ưu AdamW**: Tách riêng suy giảm trọng số ($L_2$ weight decay $= 10^{-4}$) khỏi cập nhật moment bậc 1, 2 ($\text{lr} = 10^{-3}$), giúp tăng khả năng tổng quát hóa.
5. **ReduceLROnPlateau**: Giảm 50% learning rate khi `val_loss` không giảm sau 5 epoch liên tiếp (`patience=5, factor=0.5`).
6. **Best Checkpoint Saving**: Chỉ lưu trọng số vào `models/morse_bilstm.pth` khi đạt đỉnh `val_acc` mới.

---

## ⏱️ 8. Thuật Toán Xử Lý Luồng & Bộ Máy Trạng Thái Hữu Hạn (FSM Debouncing)

Cài đặt trong vòng lặp chính của [`app.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/app.py):

### 8.1. Cửa sổ trượt (Sliding Window FIFO)
Hàng đợi FIFO lưu đúng 30 frame gần nhất: đẩy 1 frame cũ nhất ra và nạp 1 frame mới vào tại mỗi chu kỳ camera ($\mathcal{O}(1)$).

### 8.2. Biểu quyết kết hợp an toàn (Hybrid Fusion)
- Nếu Rule-based phát hiện `commit` (xòe tay), hệ thống ghi đè và **tuyệt đối không cho phép** nhận nhầm thành `dot` hay `dash`.

### 8.3. Bộ máy trạng thái FSM 4 cơ chế chống rung:
1. **Lọc ổn định (Hold Filter)**: Cử chỉ phải giữ ổn định liên tục $\ge 4$ frame ($\sim 130$ ms) mới hợp lệ.
2. **Kích hoạt sườn xung (Edge-Triggered)**: Chỉ kích hoạt đúng 1 lần khi đủ điều kiện, không lặp lại khi tay giữ nguyên.
3. **Thời gian làm nguội (Cooldown)**: Khóa kích hoạt trong $12$ frame ($\sim 400$ ms) sau khi ghi nhận.
4. **Khóa chốt thả lỏng (Idle Reset Lock)**: Bắt buộc người dùng phải thả lỏng tay về trạng thái `idle` ít nhất $2$ frame thì mới mở chốt cho cử chỉ kế tiếp.

---

## 🔤 9. Thuật Toán Tra Cứu & Dịch Mã Morse (Morse Decoding Engine)

Triển khai tại [`morse_code.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/morse_code.py):

1. **Bảng băm $\mathcal{O}(1)$**: Ánh xạ chuỗi Morse sang Alphabet A-Z, 0-9 và ký tự đặc biệt.
2. **Xử lý phân cấp Token**:
   - **Ký hiệu**: Gom dấu `.` (Dot) hoặc `-` (Dash) vào `morse_buffer`.
   - **Ký tự**: Cử chỉ `commit` (xòe tay) dịch `morse_buffer` thành 1 ký tự và làm rỗng buffer.
   - **Từ**: Phím `[SPACE]` thêm khoảng trắng phân tách từ.
3. **Live Preview**: Liên tục tra cứu và hiển thị trước ký tự sắp dịch ngay trên HUD dạng `-> 'A'`.

---

## 🎨 10. Giao Diện HUD & Xử Lý Đa Luồng (Alpha Blending & Async Audio)

1. **Alpha Blending (Dark Glassmorphism)**:
   - Cài đặt tại [`utils.py: draw_hud`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/utils.py#L152-L276).
   - Hòa trộn: $\mathbf{I}_{\text{out}} = 0.82 \cdot \mathbf{I}_{\text{overlay}} + 0.18 \cdot \mathbf{I}_{\text{frame}}$ tạo nền mờ kính tối sang trọng, không che khuất bàn tay.
2. **Âm thanh phi chặn (Non-blocking Async Audio)**:
   - Cài đặt tại [`app.py: play_beep`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/app.py#L48-L55).
   - Phát âm qua luồng độc lập (`threading.Thread(daemon=True)`) giúp camera không bị giật lag khi phát tiếng bíp chuẩn Morse (Dot: 850Hz/90ms, Dash: 850Hz/240ms).

---

## 📊 11. Bảng Tổng Hợp Độ Phức Tạp Thuật Toán (Time & Space Complexity)

| Thuật toán / Thành phần | Module | Độ phức tạp thời gian | Bộ nhớ (Space) | Mục đích chính |
| :--- | :--- | :---: | :---: | :--- |
| **Palm Detection (SSD)** | `MediaPipe` | $\mathcal{O}(W \times H)$ | $\mathcal{O}(W \times H)$ | Phát hiện vùng bao tay khi mất dấu |
| **Landmark Tracking** | `MediaPipe` | $\mathcal{O}(256^2)$ | $\mathcal{O}(1)$ | Hồi quy 21 khớp 3D tốc độ cao |
| **Chuẩn hóa không gian** | [`utils.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/utils.py#L47-L68) | $\mathcal{O}(1)$ ($21$ điểm) | $\mathcal{O}(63)$ floats | Bất biến vị trí và tỉ lệ xa/gần |
| **Hình học 3D Heuristic** | [`utils.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/utils.py#L83-L150) | $\mathcal{O}(1)$ | $\mathcal{O}(1)$ | Chốt chặn an toàn chống nhận diện sai |
| **Bi-LSTM Forward** | [`model.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/model.py#L164-L178) | $\mathcal{O}(T \cdot L \cdot H^2)$ | $\mathcal{O}(T \cdot H)$ | Học ngữ cảnh cử chỉ 2 chiều (30 frame) |
| **Global Avg Pooling** | [`model.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/model.py#L173) | $\mathcal{O}(T \cdot H)$ | $\mathcal{O}(H)$ | Bất biến dịch chuyển thời gian |
| **Sliding Window FIFO** | [`app.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/app.py#L138-L140) | $\mathcal{O}(1)$ | $\mathcal{O}(30 \times 63)$ | Duy trì cửa sổ trượt thời gian thực |
| **FSM State Evaluation** | [`app.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/app.py#L184-L253) | $\mathcal{O}(1)$ | $\mathcal{O}(1)$ | Khử rung tín hiệu, chống spam ký tự |
| **Tra cứu mã Morse** | [`morse_code.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/morse_code.py#L59-L67) | $\mathcal{O}(1)$ | $\mathcal{O}(1)$ | Dịch chuỗi chấm gạch sang ký tự |
| **Alpha Blending HUD** | [`utils.py`](file:///d:/Source%20Code%20M%C3%A3%20Morse/MediaPipe%20+Bi%20-%20LSTM/utils.py#L152-L276) | $\mathcal{O}(W \times H)$ | $\mathcal{O}(W \times H)$ | Hiển thị thông tin trực quan mờ kính |

---

## ⚖️ 12. Đánh Giá & Hướng Phát Triển

### 12.1. Ưu điểm nổi bật:
- **Bất biến kép**: Bất biến không gian (nhờ chuẩn hóa tọa độ) và bất biến thời gian (nhờ Global Average Pooling).
- **Độ chính xác cao**: Cơ chế lai (Hybrid Decision) giữa Rule-based và Bi-LSTM loại bỏ triệt để xung đột giữa xòe tay và dấu chấm.
- **Trải nghiệm mượt mà**: Chống lặp phím qua FSM Debounce và âm thanh phi chặn đa luồng.
- **Tối ưu phần cứng**: Đầu vào dạng tọa độ xương giúp mô hình Bi-LSTM siêu nhẹ ($\sim 2$ MB), chạy mượt trên CPU máy tính phổ thông ($>30$ FPS).

### 12.2. Hướng nâng cấp mở rộng:
- Tích hợp mô hình ngôn ngữ n-gram hoặc GPT mini để tự động sửa lỗi chính tả từ vựng sau giải mã.
- Hỗ trợ thao tác 2 tay đồng thời (1 tay nhập mã, 1 tay điều khiển lệnh Space / Backspace).
- Xuất mô hình sang ONNX Runtime / TensorRT để triển khai trên vi xử lý nhúng (Raspberry Pi, Jetson Nano).

---
*Tài liệu rút gọn súc tích, giữ nguyên 100% nội dung cốt lõi và các công thức kỹ thuật của dự án.*
