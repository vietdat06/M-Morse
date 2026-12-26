"""
Bộ giải mã bảng mã Morse quốc tế (không phụ thuộc mô hình AI hay GUI).
"""

from __future__ import annotations

from typing import Dict

from config.settings import MORSE_CODE_DICT


class MorseDecoder:
    """Chuyển đổi chuỗi tín hiệu dot/dash (ví dụ '.-') thành ký tự ('A')."""

    def __init__(self, code_dict: Dict[str, str] | None = None) -> None:
        self.code_dict: Dict[str, str] = code_dict or MORSE_CODE_DICT

    def decode(self, morse_sequence: str) -> str:
        """
        Giải mã một cụm Morse thành ký tự tương ứng.
        Nếu chuỗi rỗng trả về '', nếu mã không tồn tại trong bảng trả về '?'.
        """
        if not morse_sequence:
            return ""
        return self.code_dict.get(morse_sequence, "?")

    def is_valid(self, morse_sequence: str) -> bool:
        """Kiểm tra cụm Morse có nằm trong bảng mã quốc tế hay không."""
        return bool(morse_sequence) and morse_sequence in self.code_dict
