"""
Bộ xử lý trạng thái cử chỉ (Gesture State Machine) dùng chung cho CẢ YOLOv8 và ST-GCN.

Nguyên tắc thiết kế quan trọng:
1. KHÔNG dùng thời lượng giữ tay để phân biệt dấu chấm (.) và dấu gạch (-).
   Danh tính cử chỉ quyết định trực tiếp: fist='.', palm='-', ok=xác nhận & dấu cách.
2. Edge-triggered (kích hoạt theo sườn lên) + bắt buộc NHẢ TAY (release) trước khi
   chấp nhận lần kích hoạt tiếp theo: giữ lì một cử chỉ KHÔNG bao giờ bắn lặp tín hiệu.
3. Làm mượt thời gian bằng bầu chọn đa số (majority voting) trên cửa sổ smoothing_window
   frame gần nhất để chống nhấp nháy do 1-2 frame nhận diện sai.
4. Chống mất dấu tạm thời: cần `release_frames` frame liên tiếp không có cử chỉ (hoặc đổi
   sang cử chỉ khác) mới mở khóa (re-arm) cho lần bấm tiếp theo.
5. Cooldown tối thiểu `cooldown_sec` giây sau mỗi lần phát sự kiện để chống rung tay.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Optional

from config.settings import CLASSES


@dataclass
class GestureEvent:
    """Kết quả trả về mỗi frame từ GestureProcessor."""

    smoothed_gesture: Optional[str]     # Cử chỉ sau khi lọc nhiễu (None nếu chưa ổn định)
    triggered_gesture: Optional[str]    # Cử chỉ vừa KÍCH HOẠT trong frame này (chỉ 1 lần mỗi lượt)
    locked_gesture: Optional[str]       # Cử chỉ đang bị khóa (đợi người dùng nhả tay)
    in_cooldown: bool                   # True nếu đang trong thời gian nghỉ cooldown
    vote_ratio: float                   # Tỷ lệ phiếu bầu [0.0..1.0] của cử chỉ thắng trong cửa sổ
    state_label: str                    # Mô tả ngắn trạng thái cho HUD/GUI


class GestureProcessor:
    """Máy trạng thái xử lý đầu ra thô ('fist', 'palm', 'ok', hoặc None) từ mô hình AI."""

    def __init__(
        self,
        smoothing_window: int = 5,
        smoothing_min_votes: int = 3,
        release_frames: int = 4,
        cooldown_sec: float = 0.35,
    ) -> None:
        self.smoothing_window = max(1, int(smoothing_window))
        self.smoothing_min_votes = max(1, min(self.smoothing_window, int(smoothing_min_votes)))
        self.release_frames = max(1, int(release_frames))
        self.cooldown_sec = max(0.0, float(cooldown_sec))

        self._history: Deque[Optional[str]] = deque(maxlen=self.smoothing_window)
        self._locked_gesture: Optional[str] = None
        self._release_counter: int = 0
        self._last_trigger_time: float = 0.0

    def update_params(
        self,
        smoothing_window: int,
        smoothing_min_votes: int,
        release_frames: int,
        cooldown_sec: float,
    ) -> None:
        """Cập nhật ngưỡng động khi người dùng lưu cấu hình trong Settings Dialog."""
        new_win = max(1, int(smoothing_window))
        if new_win != self.smoothing_window:
            self.smoothing_window = new_win
            self._history = deque(self._history, maxlen=self.smoothing_window)
        self.smoothing_min_votes = max(1, min(self.smoothing_window, int(smoothing_min_votes)))
        self.release_frames = max(1, int(release_frames))
        self.cooldown_sec = max(0.0, float(cooldown_sec))

    def reset(self) -> None:
        """Đặt lại toàn bộ bộ đệm lịch sử và trạng thái khóa (dùng khi đổi mô hình/reset)."""
        self._history.clear()
        self._locked_gesture = None
        self._release_counter = 0
        self._last_trigger_time = 0.0

    def _majority_vote(self) -> tuple[Optional[str], float]:
        """Thực hiện bầu chọn đa số trên cửa sổ frame gần nhất."""
        if not self._history:
            return None, 0.0
        counts = Counter(self._history)
        winner, votes = counts.most_common(1)[0]
        ratio = votes / float(len(self._history))
        if winner is None or winner not in CLASSES:
            return None, ratio
        if votes >= self.smoothing_min_votes:
            return winner, ratio
        return None, ratio

    def process(self, raw_gesture: Optional[str], now: Optional[float] = None) -> GestureEvent:
        """
        Xử lý một nhãn cử chỉ thô trong frame hiện tại.

        Tham số:
            raw_gesture: 'fist', 'palm', 'ok' (đã qua ngưỡng confidence của model) hoặc None.
            now: Timestamp (giây) tùy chọn phục vụ kiểm thử đơn vị (unit test).
        """
        current_time = time.monotonic() if now is None else float(now)

        # Chỉ nhận 3 cử chỉ hợp lệ; mọi giá trị khác (kể cả 'unknown') quy về None
        normalized = raw_gesture.lower() if isinstance(raw_gesture, str) else None
        if normalized not in CLASSES:
            normalized = None

        self._history.append(normalized)
        smoothed, vote_ratio = self._majority_vote()

        in_cooldown = (
            self._last_trigger_time > 0.0
            and (current_time - self._last_trigger_time) < self.cooldown_sec
        )

        # Trường hợp đang khóa vì người dùng vẫn giữ cử chỉ đã kích hoạt
        if self._locked_gesture is not None:
            if smoothed == self._locked_gesture:
                # Vẫn đang giữ nguyên cử chỉ cũ -> reset bộ đếm nhả tay, KHÔNG bắn lặp
                self._release_counter = 0
                return GestureEvent(
                    smoothed_gesture=smoothed,
                    triggered_gesture=None,
                    locked_gesture=self._locked_gesture,
                    in_cooldown=in_cooldown,
                    vote_ratio=vote_ratio,
                    state_label=f"Đang giữ {self._locked_gesture.upper()} (cần nhả tay)",
                )

            if smoothed is None:
                # Không còn thấy cử chỉ cũ -> tăng dần bộ đếm nhả tay để chịu mất dấu tạm thời
                self._release_counter += 1
                if self._release_counter >= self.release_frames:
                    self._locked_gesture = None
                    self._release_counter = 0
                    return GestureEvent(
                        smoothed_gesture=None,
                        triggered_gesture=None,
                        locked_gesture=None,
                        in_cooldown=in_cooldown,
                        vote_ratio=vote_ratio,
                        state_label="Đã nhả tay - Sẵn sàng",
                    )
                return GestureEvent(
                    smoothed_gesture=None,
                    triggered_gesture=None,
                    locked_gesture=self._locked_gesture,
                    in_cooldown=in_cooldown,
                    vote_ratio=vote_ratio,
                    state_label=f"Đang nhả tay ({self._release_counter}/{self.release_frames})",
                )

            # Chuyển thẳng từ cử chỉ A sang cử chỉ B ổn định (ví dụ fist -> palm)
            self._locked_gesture = None
            self._release_counter = 0

        # Chưa có cử chỉ ổn định
        if smoothed is None:
            return GestureEvent(
                smoothed_gesture=None,
                triggered_gesture=None,
                locked_gesture=None,
                in_cooldown=in_cooldown,
                vote_ratio=vote_ratio,
                state_label="Đang chờ cử chỉ..." if not in_cooldown else "Nghỉ cooldown...",
            )

        # Có cử chỉ ổn định nhưng vẫn đang cooldown
        if in_cooldown:
            return GestureEvent(
                smoothed_gesture=smoothed,
                triggered_gesture=None,
                locked_gesture=None,
                in_cooldown=True,
                vote_ratio=vote_ratio,
                state_label="Nghỉ cooldown...",
            )

        # KÍCH HOẠT SỰ KIỆN MỚI (chỉ 1 lần duy nhất cho lượt giữ tay này)
        self._locked_gesture = smoothed
        self._release_counter = 0
        self._last_trigger_time = current_time
        return GestureEvent(
            smoothed_gesture=smoothed,
            triggered_gesture=smoothed,
            locked_gesture=self._locked_gesture,
            in_cooldown=True,
            vote_ratio=vote_ratio,
            state_label=f"Kích hoạt: {smoothed.upper()}",
        )
