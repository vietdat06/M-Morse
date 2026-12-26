"""
Điểm khởi chạy trung tâm cho ứng dụng Hand Morse AI (PySide6 Desktop Dashboard).

Chạy bằng lệnh:
    python main.py
"""

from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication

from config.settings import ensure_project_dirs
from gui.main_window import MainWindow


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--yolo-only", action="store_true")
    args, qt_args = parser.parse_known_args(sys.argv[1:])

    ensure_project_dirs()
    app = QApplication([sys.argv[0], *qt_args])
    window = MainWindow(yolo_only=args.yolo_only)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
