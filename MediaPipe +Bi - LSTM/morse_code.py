"""
Module tra cứu và chuyển đổi mã Morse chuẩn Quốc tế.
Hỗ trợ giải mã từ chuỗi chấm gạch sang ký tự chữ và số.
"""

MORSE_CODE_DICT = {
    # Bảng chữ cái Alphabet A-Z
    '.-': 'A',
    '-...': 'B',
    '-.-.': 'C',
    '-..': 'D',
    '.': 'E',
    '..-.': 'F',
    '--.': 'G',
    '....': 'H',
    '..': 'I',
    '.---': 'J',
    '-.-': 'K',
    '.-..': 'L',
    '--': 'M',
    '-.': 'N',
    '---': 'O',
    '.--.': 'P',
    '--.-': 'Q',
    '.-.': 'R',
    '...': 'S',
    '-': 'T',
    '..-': 'U',
    '...-': 'V',
    '.--': 'W',
    '-..-': 'X',
    '-.--': 'Y',
    '--..': 'Z',
    # Chữ số 0-9
    '-----': '0',
    '.----': '1',
    '..---': '2',
    '...--': '3',
    '....-': '4',
    '.....': '5',
    '-....': '6',
    '--...': '7',
    '---..': '8',
    '----.': '9',
    # Ký tự câu thông dụng
    '.-.-.-': '.',
    '--..--': ',',
    '..--..': '?',
    '-.-.--': '!',
    '-....-': '-',
    '-..-.': '/',
    '.--.-.': '@'
}

# Ánh xạ ngược: Ký tự -> Mã Morse
CHAR_TO_MORSE = {v: k for k, v in MORSE_CODE_DICT.items()}


def decode_morse_symbol(morse_seq: str) -> str:
    """
    Giải mã một chuỗi Morse của 1 ký tự (ví dụ: '.-' -> 'A').
    Nếu chuỗi không hợp lệ, trả về '?'
    """
    morse_seq = morse_seq.strip().replace('_', '-')
    if not morse_seq:
        return ""
    return MORSE_CODE_DICT.get(morse_seq, "?")


def decode_morse_sentence(morse_sentence: str) -> str:
    """
    Giải mã câu mã Morse:
    - Các ký tự cách nhau bởi khoảng trắng đơn ' '
    - Các từ cách nhau bởi dấu gạch chéo '/' hoặc 3 khoảng trắng '   '
    """
    words = morse_sentence.strip().split(" / ") if " / " in morse_sentence else morse_sentence.strip().split("   ")
    decoded_words = []

    for word in words:
        letters = word.split(" ")
        decoded_letters = [decode_morse_symbol(sym) for sym in letters if sym]
        decoded_words.append("".join(decoded_letters))

    return " ".join(decoded_words)
