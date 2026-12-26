"""
Morse Engine độc lập dùng chung cho cả hai mô hình YOLOv8 và ST-GCN.

Nhiệm vụ:
- Nhận tín hiệu cử chỉ đã qua bộ lọc chống rung (`GestureProcessor`): 'fist', 'palm', 'ok'.
- Áp dụng đúng quy tắc mã Morse cố định:
    * 'fist' -> Thêm dấu chấm (.)
    * 'palm' -> Thêm dấu gạch (-)
    * 'ok'   -> Xác nhận giải mã chuỗi Morse hiện tại thành ký tự và thêm dấu cách (' ')
- Phát âm thanh phản hồi bất đồng bộ (không chặn luồng camera/GUI).
"""

from __future__ import annotations

import threading
from typing import Optional, Tuple

from config.settings import GESTURE_TO_ACTION
from engine.gesture_processor import GestureEvent, GestureProcessor
from engine.morse_decoder import MorseDecoder

# Hỗ trợ âm thanh phản hồi gốc trên Windows (winsound không cần cài thêm thư viện)
try:
    import winsound

    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


def play_tone_async(freq: int, duration_ms: int, enabled: bool = True) -> None:
    """Phát tiếng bíp trong luồng daemon riêng để không gây giật hình webcam."""
    if not enabled or not HAS_WINSOUND:
        return

    def _beep() -> None:
        try:
            winsound.Beep(int(freq), int(duration_ms))
        except Exception:
            pass

    threading.Thread(target=_beep, daemon=True).start()


class MorseEngine:
    """Bộ quản lý chuỗi Morse, văn bản đã giải mã và phản hồi âm thanh."""

    def __init__(
        self,
        gesture_processor: Optional[GestureProcessor] = None,
        decoder: Optional[MorseDecoder] = None,
        enable_audio: bool = True,
    ) -> None:
        self.processor = gesture_processor or GestureProcessor()
        self.decoder = decoder or MorseDecoder()
        self.enable_audio = bool(enable_audio)

        self.morse_buffer: str = ""       # Chuỗi tín hiệu hiện tại (ví dụ '.-')
        self.decoded_sentence: str = ""   # Văn bản đã giải mã (ví dụ 'A B ')
        self.last_action: Optional[str] = None
        self.last_action_desc: str = "Sẵn sàng"

    def process_raw_gesture(
        self, raw_gesture: Optional[str], now: Optional[float] = None
    ) -> Tuple[Optional[str], GestureEvent]:
        """
        Đưa dự đoán thô từ YOLOv8 hoặc ST-GCN qua GestureProcessor rồi cập nhật Morse.
        Trả về: (action_performed, gesture_event)
        """
        event = self.processor.process(raw_gesture, now=now)
        action = None
        if event.triggered_gesture is not None:
            action = self.apply_gesture(event.triggered_gesture)
        return action, event

    def apply_gesture(self, gesture: str) -> Optional[str]:
        """
        Áp dụng trực tiếp một sự kiện cử chỉ ĐÃ ĐƯỢC CHỐT ('fist', 'palm', 'ok').
        Không phụ thuộc mô hình AI nào đã tạo ra nó.
        """
        action = GESTURE_TO_ACTION.get(gesture.lower())
        if action is None:
            return None

        if action == "DOT":
            self.morse_buffer += "."
            self.last_action = "DOT"
            self.last_action_desc = "Thêm dấu chấm (.)"
            # Tiếng tít ngắn (900Hz, 120ms)
            play_tone_async(900, 120, self.enable_audio)

        elif action == "DASH":
            self.morse_buffer += "-"
            self.last_action = "DASH"
            self.last_action_desc = "Thêm dấu gạch (-)"
            # Tiếng tè dài hơn (900Hz, 320ms)
            play_tone_async(900, 320, self.enable_audio)

        elif action == "CONFIRM":
            self.last_action = "CONFIRM"
            if self.morse_buffer:
                char = self.decoder.decode(self.morse_buffer)
                self.decoded_sentence += f"{char} "
                if char == "?":
                    self.last_action_desc = (
                        f"Mã không hợp lệ '{self.morse_buffer}' -> [? ]"
                    )
                    play_tone_async(400, 260, self.enable_audio)
                else:
                    self.last_action_desc = (
                        f"Xác nhận '{self.morse_buffer}' -> [{char}] + khoảng trắng"
                    )
                    play_tone_async(1400, 160, self.enable_audio)
                self.morse_buffer = ""
            else:
                # Nếu chưa có cụm Morse nào mà người dùng giơ OK -> chỉ thêm space nếu cần
                if self.decoded_sentence and not self.decoded_sentence.endswith(" "):
                    self.decoded_sentence += " "
                self.last_action_desc = "Thêm khoảng trắng phân tách từ"
                play_tone_async(1100, 120, self.enable_audio)

        return action

    def get_preview_char(self) -> str:
        """Xem trước ký tự tương ứng với chuỗi dot/dash đang nhập."""
        return self.decoder.decode(self.morse_buffer)

    def reset_sequence(self) -> None:
        """Xóa chuỗi Morse đang nhập và reset trạng thái chống rung (giữ nguyên văn bản đã dịch)."""
        self.morse_buffer = ""
        self.processor.reset()
        self.last_action = None
        self.last_action_desc = "Đã đặt lại chuỗi Morse"

    def clear_text(self) -> None:
        """Xóa toàn bộ văn bản đã giải mã."""
        self.decoded_sentence = ""
        self.last_action = None
        self.last_action_desc = "Đã xóa văn bản"

    def reset_all(self) -> None:
        """Xóa cả chuỗi Morse, văn bản đã giải mã và trạng thái cử chỉ."""
        self.morse_buffer = ""
        self.decoded_sentence = ""
        self.processor.reset()
        self.last_action = None
        self.last_action_desc = "Đã đặt lại toàn bộ"
