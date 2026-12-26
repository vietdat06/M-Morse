"""
Tiện ích phát hiện và lựa chọn thiết bị tính toán (CPU / CUDA GPU) và chế độ FP16.
"""

from __future__ import annotations

import torch


def resolve_device(preferred: str = "auto") -> torch.device:
    """
    Trả về torch.device hợp lệ dựa trên lựa chọn người dùng và phần cứng thực tế.

    Tham số:
        preferred: 'auto', 'cpu', hoặc 'cuda'.
            - 'auto': Tự động dùng CUDA nếu GPU khả dụng, ngược lại fallback về CPU.
            - 'cuda': Dùng GPU nếu khả dụng; nếu máy không có CUDA sẽ an toàn fallback CPU.
            - 'cpu' : Luôn chạy trên CPU (hữu ích khi muốn so sánh tốc độ CPU).
    """
    pref = (preferred or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def supports_fp16(device: torch.device, requested: bool = True) -> bool:
    """
    Kiểm tra xem có nên bật FP16 (half precision) hay không.
    FP16 chỉ thực sự nhanh và ổn định trên GPU NVIDIA hỗ trợ CUDA; trên CPU luôn trả False.
    """
    return bool(requested and device.type == "cuda" and torch.cuda.is_available())


def get_device_label(device: torch.device) -> str:
    """Trả về tên thiết bị dễ đọc để hiển thị lên GUI và báo cáo benchmark."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        try:
            name = torch.cuda.get_device_name(idx)
        except Exception:
            name = "CUDA GPU"
        return f"GPU ({name})"
    return "CPU"


def get_process_memory_mb() -> float:
    """Ước lượng RAM tiến trình hiện tại (MB) nếu psutil có sẵn, nếu không trả 0.0."""
    try:
        import psutil  # type: ignore

        proc = psutil.Process()
        return proc.memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0
