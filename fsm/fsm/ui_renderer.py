"""
ui_renderer.py
Vẽ giao diện hiển thị (HUD - Heads-Up Display) trực tiếp lên khung hình camera sử dụng OpenCV.
Bao gồm:
  - Khung thông tin trạng thái FSM (State Pill).
  - Khung hiển thị chuỗi Morse đang gõ và ký tự dự kiến.
  - Thanh đếm ngược trực quan (Progress Bars) cho Letter Timeout và Word Timeout.
  - Hộp văn bản kết quả đã giải mã kèm con trỏ nhấp nháy.
  - Bảng hướng dẫn phím tắt & cử chỉ tiện lợi (toggleable).
"""

import time
from typing import Tuple
import cv2
import numpy as np
from detector import GestureType
from morse_fsm import FSMState, MorseFSM


# Bảng màu BGR hiện đại
COLOR_BG_DARK = (20, 24, 30)
COLOR_TEXT_WHITE = (245, 245, 245)
COLOR_CYAN = (235, 206, 0)
COLOR_GREEN = (80, 210, 80)
COLOR_YELLOW = (0, 215, 255)
COLOR_ORANGE = (0, 140, 255)
COLOR_RED = (70, 70, 235)
COLOR_GRAY = (140, 140, 140)
COLOR_ACCENT = (255, 120, 50)


class UIRenderer:
    """Bộ dựng giao diện trực quan trên khung hình OpenCV."""

    def __init__(self):
        self.show_cheatsheet: bool = True
        self._last_cursor_toggle: float = time.time()
        self._cursor_visible: bool = True

    def toggle_cheatsheet(self) -> None:
        """Bật / Tắt bảng hướng dẫn cử chỉ."""
        self.show_cheatsheet = not self.show_cheatsheet

    def _draw_overlay_rect(
        self,
        img: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        alpha: float = 0.6,
    ) -> None:
        """Vẽ hình chữ nhật trong suốt (semi-transparent overlay)."""
        x1, y1 = pt1
        x2, y2 = pt2
        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    def render(
        self,
        frame: np.ndarray,
        fsm: MorseFSM,
        current_gesture: GestureType,
        fps: float,
    ) -> np.ndarray:
        """Vẽ toàn bộ HUD lên khung hình frame."""
        h, w = frame.shape[:2]

        # Quản lý nhấp nháy con trỏ văn bản
        now = time.time()
        if now - self._last_cursor_toggle > 0.5:
            self._cursor_visible = not self._cursor_visible
            self._last_cursor_toggle = now

        # ==================== 1. THANH TIÊU ĐỀ TRÊN CÙNG ====================
        self._draw_overlay_rect(frame, (0, 0), (w, 55), COLOR_BG_DARK, alpha=0.75)
        cv2.line(frame, (0, 55), (w, 55), (70, 85, 105), 1)

        # Tiêu đề ứng dụng
        cv2.putText(
            frame,
            "MORSE HAND DECODER",
            (18, 36),
            cv2.FONT_HERSHEY_DUPLEX,
            0.8,
            COLOR_CYAN,
            2,
            cv2.LINE_AA,
        )

        # Hiển thị FPS
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            (w - 120, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            COLOR_GRAY,
            1,
            cv2.LINE_AA,
        )

        # Huy hiệu Trạng thái FSM (State Badge)
        state_str = fsm.state.value
        if fsm.state == FSMState.IDLE:
            badge_color = COLOR_CYAN
            badge_text = "FSM: IDLE (CHO CU CHI)"
        elif fsm.state == FSMState.PINCH_DOT:
            badge_color = COLOR_GREEN
            badge_text = "FSM: CHAM (.)"
        elif fsm.state == FSMState.PINCH_DASH:
            badge_color = COLOR_ORANGE
            badge_text = "FSM: GACH (-)"
        elif fsm.state == FSMState.FIST_DELETE:
            badge_color = COLOR_RED
            badge_text = "FSM: XOA (BACKSPACE)"
        else:
            badge_color = COLOR_GRAY
            badge_text = "FSM: CHO BAN TAY"

        badge_x = 340
        self._draw_overlay_rect(
            frame, (badge_x, 12), (badge_x + 270, 44), badge_color, alpha=0.3
        )
        cv2.rectangle(frame, (badge_x, 12), (badge_x + 270, 44), badge_color, 1)
        cv2.putText(
            frame,
            badge_text,
            (badge_x + 12, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            badge_color,
            2,
            cv2.LINE_AA,
        )

        # ==================== 2. KHUNG KẾT QUẢ DƯỚI CÙNG ====================
        card_h = 165
        card_y = h - card_h
        self._draw_overlay_rect(frame, (0, card_y), (w, h), COLOR_BG_DARK, alpha=0.82)
        cv2.line(frame, (0, card_y), (w, card_y), (70, 85, 105), 1)

        # Dòng 2.1: Chuỗi Morse hiện tại & Dự đoán ký tự
        morse_display = fsm.morse_buffer if fsm.morse_buffer else "[Trong]"
        prospective = fsm.get_prospective_character()
        preview_text = f" -> '{prospective}'" if prospective else ""

        cv2.putText(
            frame,
            "Morse Buffer:",
            (20, card_y + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            COLOR_GRAY,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"{morse_display}{preview_text}",
            (160, card_y + 35),
            cv2.FONT_HERSHEY_DUPLEX,
            0.8,
            COLOR_YELLOW,
            2,
            cv2.LINE_AA,
        )

        # Dòng 2.2: Thanh đếm ngược tiến trình (Letter & Word Timeout)
        letter_prog, word_prog = fsm.get_progress_bars()
        bar_x = 480
        bar_w = 260
        bar_h = 12

        if fsm.morse_buffer:
            # Đang đếm ngược chốt chữ cái
            cv2.putText(
                frame,
                "Chot chu:",
                (bar_x - 110, card_y + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                COLOR_GRAY,
                1,
                cv2.LINE_AA,
            )
            # Khung nền thanh bar
            cv2.rectangle(
                frame, (bar_x, card_y + 23), (bar_x + bar_w, card_y + 23 + bar_h), (50, 55, 65), -1
            )
            fill_w = int(bar_w * letter_prog)
            cv2.rectangle(
                frame,
                (bar_x, card_y + 23),
                (bar_x + fill_w, card_y + 23 + bar_h),
                COLOR_YELLOW,
                -1,
            )
            cv2.rectangle(
                frame, (bar_x, card_y + 23), (bar_x + bar_w, card_y + 23 + bar_h), (120, 130, 140), 1
            )

        elif fsm.decoded_text and not fsm.decoded_text.endswith(" "):
            # Đang đếm ngược thêm dấu cách
            cv2.putText(
                frame,
                "Dau cach:",
                (bar_x - 110, card_y + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                COLOR_GRAY,
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                frame, (bar_x, card_y + 23), (bar_x + bar_w, card_y + 23 + bar_h), (50, 55, 65), -1
            )
            fill_w = int(bar_w * word_prog)
            cv2.rectangle(
                frame,
                (bar_x, card_y + 23),
                (bar_x + fill_w, card_y + 23 + bar_h),
                COLOR_GREEN,
                -1,
            )
            cv2.rectangle(
                frame, (bar_x, card_y + 23), (bar_x + bar_w, card_y + 23 + bar_h), (120, 130, 140), 1
            )

        # Dòng 2.3: Văn bản kết quả đã giải mã (Decoded Text Output)
        cursor = "_" if self._cursor_visible else " "
        display_text = fsm.decoded_text + cursor
        cv2.putText(
            frame,
            "VAN BAN:",
            (20, card_y + 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            COLOR_CYAN,
            2,
            cv2.LINE_AA,
        )

        # Hộp chứa văn bản
        text_box_x = 130
        text_box_w = w - text_box_x - 20
        cv2.rectangle(
            frame,
            (text_box_x, card_y + 58),
            (text_box_x + text_box_w, card_y + 100),
            (35, 42, 52),
            -1,
        )
        cv2.rectangle(
            frame,
            (text_box_x, card_y + 58),
            (text_box_x + text_box_w, card_y + 100),
            (80, 100, 125),
            1,
        )

        # Cắt ngắn nếu chuỗi quá dài để không tràn hộp
        max_chars = int(text_box_w / 18)
        trimmed_text = (
            display_text
            if len(display_text) <= max_chars
            else "..." + display_text[-(max_chars - 3):]
        )
        cv2.putText(
            frame,
            trimmed_text,
            (text_box_x + 12, card_y + 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            COLOR_TEXT_WHITE,
            2,
            cv2.LINE_AA,
        )

        # Dòng 2.4: Thông báo sự kiện gần nhất (Event Log)
        cv2.putText(
            frame,
            f"Su kien: {fsm.last_event_message}",
            (20, card_y + 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            COLOR_GRAY,
            1,
            cv2.LINE_AA,
        )

        # Dòng 2.5: Phím tắt điều khiển nhanh
        shortcuts_text = "[C]: Xoa het  |  [H]: An/Hien huong dan  |  [ESC]: Thoat"
        cv2.putText(
            frame,
            shortcuts_text,
            (w - 430, card_y + 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLOR_GRAY,
            1,
            cv2.LINE_AA,
        )

        # ==================== 3. BẢNG HƯỚNG DẪN CỬ CHỈ (CHEATSHEET) ====================
        if self.show_cheatsheet:
            sheet_w = 260
            sheet_h = 165
            sheet_x = 20
            sheet_y = 70

            self._draw_overlay_rect(
                frame,
                (sheet_x, sheet_y),
                (sheet_x + sheet_w, sheet_y + sheet_h),
                COLOR_BG_DARK,
                alpha=0.75,
            )
            cv2.rectangle(
                frame,
                (sheet_x, sheet_y),
                (sheet_x + sheet_w, sheet_y + sheet_h),
                (80, 100, 125),
                1,
            )

            cv2.putText(
                frame,
                "QUY UOC CU CHI",
                (sheet_x + 12, sheet_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                COLOR_CYAN,
                2,
                cv2.LINE_AA,
            )

            guides = [
                ("Chum Cai + Tro", "-> Cham (.)", COLOR_GREEN),
                ("Chum Cai + Giua", "-> Gach (-)", COLOR_ORANGE),
                ("Nam chat tay", "-> Xoa (Del)", COLOR_RED),
                ("Mo tay > 1.0s", "-> Chot chu", COLOR_YELLOW),
                ("Mo tay > 2.5s", "-> Dau cach", COLOR_TEXT_WHITE),
            ]

            line_y = sheet_y + 50
            for left, right, color in guides:
                cv2.putText(
                    frame,
                    left,
                    (sheet_x + 12, line_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    COLOR_TEXT_WHITE,
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    right,
                    (sheet_x + 155, line_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                line_y += 22

        return frame
