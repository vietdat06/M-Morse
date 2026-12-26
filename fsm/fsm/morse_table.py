"""
morse_table.py
Bảng mã Morse chuẩn quốc tế (ITU Morse Code) cho các chữ cái (A-Z) và chữ số (0-9).
Cung cấp các hàm tra cứu và giải mã chuỗi Morse.
"""

from typing import Dict, Optional

# Bảng mã Morse chuẩn quốc tế (ITU)
MORSE_CODE_DICT: Dict[str, str] = {
    # Chữ cái A-Z
    "A": ".-",
    "B": "-...",
    "C": "-.-.",
    "D": "-..",
    "E": ".",
    "F": "..-.",
    "G": "--.",
    "H": "....",
    "I": "..",
    "J": ".---",
    "K": "-.-",
    "L": ".-..",
    "M": "--",
    "N": "-.",
    "O": "---",
    "P": ".--.",
    "Q": "--.-",
    "R": ".-.",
    "S": "...",
    "T": "-",
    "U": "..-",
    "V": "...-",
    "W": ".--",
    "X": "-..-",
    "Y": "-.--",
    "Z": "--..",
    # Chữ số 0-9
    "0": "-----",
    "1": ".----",
    "2": "..---",
    "3": "...--",
    "4": "....-",
    "5": ".....",
    "6": "-....",
    "7": "--...",
    "8": "---..",
    "9": "----.",
}

# Bảng tra cứu ngược: từ chuỗi Morse sang ký tự
REVERSE_MORSE_DICT: Dict[str, str] = {value: key for key, value in MORSE_CODE_DICT.items()}


def decode_morse_sequence(sequence: str) -> str:
    """
    Giải mã một chuỗi ký hiệu Morse (ví dụ: '.-') sang ký tự tương ứng (ví dụ: 'A').
    Nếu không tìm thấy trong từ điển, trả về dấu '?'.
    """
    if not sequence:
        return ""
    return REVERSE_MORSE_DICT.get(sequence.strip(), "?")


def get_prospective_char(sequence: str) -> Optional[str]:
    """
    Xem trước ký tự tương ứng với chuỗi Morse hiện tại (nếu có khớp).
    Trả về None nếu chuỗi rỗng hoặc chưa khớp ký tự nào.
    """
    if not sequence:
        return None
    return REVERSE_MORSE_DICT.get(sequence.strip())
