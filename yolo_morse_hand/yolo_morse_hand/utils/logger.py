"""
Cấu hình logger thống nhất cho toàn bộ ứng dụng, ghi đồng thời ra console và file log.
"""

from __future__ import annotations

import logging
from pathlib import Path

from config.settings import LOGS_DIR


def get_logger(name: str = "HandMorseAI", log_file: Path | None = None) -> logging.Logger:
    """Trả về logger đã cấu hình handler để tránh in lặp nhiều lần."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        target_log = log_file or (LOGS_DIR / "app.log")
        file_handler = logging.FileHandler(target_log, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception:
        pass

    logger.propagate = False
    return logger
