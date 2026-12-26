"""
morse_fsm.py
Mô hình máy trạng thái hữu hạn (Finite State Machine - FSM) giải mã Morse từ cử chỉ tay.
Quản lý các trạng thái:
  - WAITING_FOR_HAND: Chưa phát hiện bàn tay
  - IDLE: Bàn tay mở, chờ cử chỉ tiếp theo và đếm ngược timeout
  - PINCH_DOT: Đang chụm ngón trỏ (.)
  - PINCH_DASH: Đang chụm ngón giữa (-)
  - FIST_DELETE: Đang nắm tay để xóa (Backspace)
"""

from enum import Enum
import time
from typing import Optional, Tuple
from detector import GestureType
from morse_table import decode_morse_sequence, get_prospective_char


class FSMState(Enum):
    WAITING_FOR_HAND = "WAITING_FOR_HAND"
    IDLE = "IDLE"
    PINCH_DOT = "PINCH_DOT"
    PINCH_DASH = "PINCH_DASH"
    FIST_DELETE = "FIST_DELETE"


class MorseFSM:
    """
    Máy trạng thái hữu hạn cho việc nhập và giải mã Morse qua cử chỉ.
    """

    def __init__(
        self,
        letter_timeout: float = 1.0,  # Thời gian mở tay (giây) để tự chốt chữ cái
        word_timeout: float = 2.5,    # Thời gian mở tay (giây) để chèn dấu cách
    ):
        self.letter_timeout = letter_timeout
        self.word_timeout = word_timeout

        # Trạng thái hiện tại
        self.state: FSMState = FSMState.WAITING_FOR_HAND

        # Bộ đệm ký hiệu Morse hiện tại (ví dụ: ['.', '-', '.'])
        self.morse_buffer: str = ""

        # Chuỗi văn bản đã giải mã hoàn chỉnh
        self.decoded_text: str = ""

        # Quản lý thời gian
        self._idle_start_time: Optional[float] = None
        self._last_event_time: float = time.time()
        self.last_event_message: str = "Khoi tao he thong"

    def update(self, current_gesture: GestureType) -> None:
        """
        Cập nhật trạng thái FSM dựa trên cử chỉ nhận diện được từ khung hình hiện tại.
        """
        now = time.time()

        # Trường hợp 1: Không có bàn tay trong khung hình
        if current_gesture == GestureType.NONE:
            self.state = FSMState.WAITING_FOR_HAND
            self._idle_start_time = None
            return

        # Khi bàn tay xuất hiện lần đầu hoặc đang ở trạng thái chờ bàn tay
        if self.state == FSMState.WAITING_FOR_HAND:
            if current_gesture == GestureType.OPEN:
                self.state = FSMState.IDLE
                self._idle_start_time = now
            return

        # Trường hợp 2: Đang ở IDLE (Bàn tay mở)
        if self.state == FSMState.IDLE:
            if current_gesture == GestureType.PINCH_INDEX:
                # Chuyển sang PINCH_DOT: ghi nhận Chấm (.)
                self.morse_buffer += "."
                self.state = FSMState.PINCH_DOT
                self.last_event_message = "Them (.) Chấm"
                self._idle_start_time = None
                return

            elif current_gesture == GestureType.PINCH_MIDDLE:
                # Chuyển sang PINCH_DASH: ghi nhận Gạch (-)
                self.morse_buffer += "-"
                self.state = FSMState.PINCH_DASH
                self.last_event_message = "Them (-) Gạch"
                self._idle_start_time = None
                return

            elif current_gesture == GestureType.FIST:
                # Chuyển sang FIST_DELETE: xóa ký hiệu hoặc ký tự
                self.state = FSMState.FIST_DELETE
                if self.morse_buffer:
                    removed = self.morse_buffer[-1]
                    self.morse_buffer = self.morse_buffer[:-1]
                    self.last_event_message = f"Xoa ky hieu '{removed}'"
                elif self.decoded_text:
                    removed_char = self.decoded_text[-1]
                    self.decoded_text = self.decoded_text[:-1]
                    self.last_event_message = f"Xoa chu '{removed_char}'"
                self._idle_start_time = None
                return

            elif current_gesture == GestureType.OPEN:
                # Vẫn đang mở bàn tay: Kiểm tra các mốc thời gian timeout
                if self._idle_start_time is None:
                    self._idle_start_time = now

                idle_duration = now - self._idle_start_time

                # 2.1 Timeout chốt ký tự (Letter Timeout)
                if self.morse_buffer and idle_duration >= self.letter_timeout:
                    char = decode_morse_sequence(self.morse_buffer)
                    self.decoded_text += char
                    self.last_event_message = f"Chot chu: '{char}' ({self.morse_buffer})"
                    self.morse_buffer = ""
                    # Đặt lại mốc thời gian để bắt đầu đếm timeout tách từ (Word Timeout)
                    self._idle_start_time = now

                # 2.2 Timeout chốt dấu cách (Word Timeout)
                elif (
                    not self.morse_buffer
                    and self.decoded_text
                    and not self.decoded_text.endswith(" ")
                    and idle_duration >= self.word_timeout
                ):
                    self.decoded_text += " "
                    self.last_event_message = "Them dau cach [Space]"
                    self._idle_start_time = now

        # Trường hợp 3: Đang ở PINCH_DOT (chỉ ghi nhận 1 lần, chờ mở tay để quay về IDLE)
        elif self.state == FSMState.PINCH_DOT:
            if current_gesture == GestureType.OPEN:
                self.state = FSMState.IDLE
                self._idle_start_time = now

        # Trường hợp 4: Đang ở PINCH_DASH (chỉ ghi nhận 1 lần, chờ mở tay để quay về IDLE)
        elif self.state == FSMState.PINCH_DASH:
            if current_gesture == GestureType.OPEN:
                self.state = FSMState.IDLE
                self._idle_start_time = now

        # Trường hợp 5: Đang ở FIST_DELETE (chỉ xóa 1 lần, chờ mở tay để quay về IDLE)
        elif self.state == FSMState.FIST_DELETE:
            if current_gesture == GestureType.OPEN:
                self.state = FSMState.IDLE
                self._idle_start_time = now

    def clear_all(self) -> None:
        """Xóa toàn bộ văn bản và bộ đệm Morse."""
        self.morse_buffer = ""
        self.decoded_text = ""
        self.last_event_message = "Da xoa toan bo van ban"
        self._idle_start_time = time.time()

    def get_progress_bars(self) -> Tuple[float, float]:
        """
        Trả về tỉ lệ tiến trình (0.0 đến 1.0) cho:
          - letter_progress: tiến trình đếm ngược chốt chữ cái
          - word_progress: tiến trình đếm ngược chèn dấu cách
        """
        if self.state != FSMState.IDLE or self._idle_start_time is None:
            return 0.0, 0.0

        elapsed = time.time() - self._idle_start_time

        letter_prog = 0.0
        word_prog = 0.0

        if self.morse_buffer:
            letter_prog = min(1.0, max(0.0, elapsed / self.letter_timeout))
        elif self.decoded_text and not self.decoded_text.endswith(" "):
            word_prog = min(1.0, max(0.0, elapsed / self.word_timeout))

        return letter_prog, word_prog

    def get_prospective_character(self) -> Optional[str]:
        """Lấy ký tự dự kiến nếu chốt chuỗi Morse hiện tại."""
        return get_prospective_char(self.morse_buffer)
