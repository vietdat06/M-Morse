"""
Bộ giải mã mã Morse (Morse Code Engine) tích hợp cơ chế chống rung nhiễu và âm thanh
"""

import time
import threading
from config import MORSE_CODE_DICT, GESTURE_TO_ACTION, HOLD_TIME_TRIGGER, COOLDOWN_TIME

# Thư viện âm thanh Windows chuẩn (không cần cài thêm)
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

def play_tone_async(freq, duration_ms):
    """Phát âm thanh trong luồng riêng biệt để không làm đơ webcam"""
    if not HAS_WINSOUND:
        return
    def _beep():
        try:
            winsound.Beep(freq, duration_ms)
        except Exception:
            pass
    threading.Thread(target=_beep, daemon=True).start()

class MorseEngine:
    def __init__(self):
        self.morse_buffer = ""      # Chuỗi dot/dash hiện tại (ví dụ: '.-')
        self.decoded_sentence = ""  # Chuỗi ký tự đã dịch (ví dụ: 'HELLO WORLD')

        self.active_gesture = None
        self.gesture_start_time = 0.0
        self.last_trigger_time = 0.0
        self.cooldown_active = False

        self.last_action_desc = "Sẵn sàng"

    def process_gesture(self, detected_gesture):
        """
        Nhận vào cử chỉ phát hiện từ YOLO trong frame hiện tại.
        Trả về: (action_performed, progress_ratio)
        - action_performed: Tên hành động vừa kích hoạt (nếu có)
        - progress_ratio: Tỉ lệ 0.0 -> 1.0 thời gian giữ tay (cho thanh tiến trình HUD)
        """
        current_time = time.time()

        # Nếu không phát hiện cử chỉ nào
        if detected_gesture is None:
            self.active_gesture = None
            self.gesture_start_time = 0.0
            self.cooldown_active = False
            return None, 0.0

        # Nếu đang trong thời gian nghỉ cooldown sau khi vừa bấm xong
        if self.cooldown_active:
            if current_time - self.last_trigger_time < COOLDOWN_TIME:
                return None, 0.0
            else:
                self.cooldown_active = False

        # Nếu bắt đầu một cử chỉ mới
        if detected_gesture != self.active_gesture:
            self.active_gesture = detected_gesture
            self.gesture_start_time = current_time
            return None, 0.0

        # Tính thời gian giữ cử chỉ này liên tục
        elapsed = current_time - self.gesture_start_time
        progress = min(1.0, elapsed / HOLD_TIME_TRIGGER)

        # Nếu đã giữ đủ lâu -> Kích hoạt hành động!
        if elapsed >= HOLD_TIME_TRIGGER:
            action = GESTURE_TO_ACTION.get(detected_gesture)
            self._execute_action(action)

            # Đặt trạng thái cooldown để tránh kích hoạt liên hồi
            self.last_trigger_time = current_time
            self.cooldown_active = True
            self.gesture_start_time = current_time
            return action, 1.0

        return None, progress

    def _execute_action(self, action):
        """Thực thi hành động tương ứng với cử chỉ"""
        if action == "DOT":
            self.morse_buffer += "."
            self.last_action_desc = "Thêm Dấu Chấm (.)"
            play_tone_async(900, 150)  # Tít ngắn (150ms)

        elif action == "DASH":
            self.morse_buffer += "-"
            self.last_action_desc = "Thêm Dấu Gạch (-)"
            play_tone_async(900, 450)  # Te dài (450ms)

        elif action == "CONFIRM":
            # Nếu đang có mã Morse trong buffer -> Dịch thành chữ cái và hiện lên luôn
            if self.morse_buffer:
                if self.morse_buffer in MORSE_CODE_DICT:
                    char = MORSE_CODE_DICT[self.morse_buffer]
                    self.decoded_sentence += char
                    self.last_action_desc = f"Xác nhận chữ: '{self.morse_buffer}' -> [{char}]"
                    play_tone_async(1400, 180)  # Ting âm thanh xác nhận
                else:
                    self.decoded_sentence += "?"
                    self.last_action_desc = f"Mã không hợp lệ: '{self.morse_buffer}' (?)"
                    play_tone_async(400, 300)
                self.morse_buffer = ""
            else:
                # Nếu buffer đang rỗng mà giơ OK -> Thêm dấu cách (Space) giữa các từ
                if len(self.decoded_sentence) > 0 and not self.decoded_sentence.endswith(" "):
                    self.decoded_sentence += " "
                    self.last_action_desc = "Thêm Dấu Cách (Khoảng trắng từ)"
                    play_tone_async(1100, 150)

        elif action == "BACKSPACE":
            # Xóa 1 ký tự
            if len(self.morse_buffer) > 0:
                self.morse_buffer = self.morse_buffer[:-1]
                self.last_action_desc = "Xóa 1 dấu Morse"
            elif len(self.decoded_sentence) > 0:
                self.decoded_sentence = self.decoded_sentence[:-1]
                self.last_action_desc = "Xóa 1 chữ cái"
            play_tone_async(500, 120)

    def get_preview_char(self):
        """Xem trước chữ cái đang được tạo bởi chuỗi morse hiện tại"""
        if not self.morse_buffer:
            return ""
        return MORSE_CODE_DICT.get(self.morse_buffer, "?")

    def reset(self):
        """Xóa toàn bộ văn bản"""
        self.morse_buffer = ""
        self.decoded_sentence = ""
        self.last_action_desc = "Đã xóa toàn bộ văn bản"
