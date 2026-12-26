"""Widget thẻ hiển thị chỉ số (KPI card) gọn gàng theo phong cách dark dashboard."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class StatCard(QFrame):
    """Hiển thị cặp (Tiêu đề nhỏ + Giá trị nổi bật)."""

    def __init__(self, title: str, initial_value: str = "-", accent: str = "#38bdf8") -> None:
        super().__init__()
        self.setObjectName("statCard")
        self.setStyleSheet(
            f"""
            QFrame#statCard {{
                background-color: #161b26;
                border: 1px solid #283244;
                border-left: 3px solid {accent};
                border-radius: 8px;
            }}
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(2)

        self.title_label = QLabel(title.upper())
        self.title_label.setStyleSheet(
            "color: #94a3b8; font-size: 10px; font-weight: 600; letter-spacing: 0.6px; border: none;"
        )
        self.value_label = QLabel(initial_value)
        self.value_label.setStyleSheet(
            f"color: #f8fafc; font-size: 16px; font-weight: 700; border: none;"
        )
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

    def set_value(self, text: str, color: str | None = None) -> None:
        self.value_label.setText(text)
        if color is not None:
            self.value_label.setStyleSheet(
                f"color: {color}; font-size: 16px; font-weight: 700; border: none;"
            )
