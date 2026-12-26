# Báo Cáo Benchmark YOLOv8 vs ST-GCN
- Thời gian đo: `2026-12-23T21:35:21`
- Thiết bị: `CPU`

## YOLOv8 (trên tập ảnh `dataset/images/val`)
| imgsz | FPS | Inference (ms) | Total (ms) | Accuracy | Macro F1 | Model Size (MB) |
|------:|----:|---------------:|-----------:|---------:|---------:|----------------:|
| 320 | 82.3 | 10.6 | 12.2 | 1.0000 | 0.3333 | 6.18 |
| 416 | 64.0 | 13.9 | 15.6 | 1.0000 | 0.3333 | 6.18 |
| 640 | 41.9 | 21.7 | 23.9 | 1.0000 | 0.3333 | 6.18 |

## ST-GCN (MediaPipe + Graph Network)
- Trọng số thật đã train: `False`
- Độ dài chuỗi T: `24`
- MediaPipe extract trung bình: `17.96 ms`
- ST-GCN forward trung bình: `3.02 ms`
- Tổng độ trễ pipeline: `20.98 ms`
- FPS ước tính: `47.66`
- Test metrics: _Chưa có trọng số ST-GCN tại D:\TaiLieuHocTap\yolo_morse_hand\weights\stgcn\best_stgcn.pth_