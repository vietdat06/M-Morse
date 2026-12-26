"""
detector.py
Nhận diện bàn tay và phân loại cử chỉ tương thích hoàn toàn với cả MediaPipe 1.x (Tasks API)
lẫn MediaPipe 0.10.x cũ (Solutions API).

Nhận diện các cử chỉ:
  - PINCH_INDEX: Chụm ngón cái + ngón trỏ  -> Tín hiệu Chấm (.)
  - PINCH_MIDDLE: Chụm ngón cái + ngón giữa -> Tín hiệu Gạch (-)
  - FIST: Nắm tay                       -> Tín hiệu Xóa (Backspace)
  - OPEN: Mở bàn tay                    -> Trạng thái Chờ / Ngắt chữ (Idle)
"""

from enum import Enum
import math
import os
import urllib.request
from typing import List, Optional, Tuple
import cv2
import numpy as np


class GestureType(Enum):
    NONE = "NONE"                  # Không phát hiện bàn tay
    OPEN = "OPEN"                  # Bàn tay mở tự nhiên (Idle)
    PINCH_INDEX = "PINCH_INDEX"    # Chụm ngón cái + ngón trỏ (.)
    PINCH_MIDDLE = "PINCH_MIDDLE"  # Chụm ngón cái + ngón giữa (-)
    FIST = "FIST"                  # Nắm chặt tay (Xóa)


# Danh sách 21 kết nối xương bàn tay chuẩn MediaPipe
HAND_CONNECTIONS = [
    # Ngón cái (Thumb)
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Ngón trỏ (Index)
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Khớp ngón giữa (Middle)
    (9, 10), (10, 11), (11, 12),
    # Ngón áp út (Ring)
    (13, 14), (14, 15), (15, 16),
    # Ngón út (Pinky)
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Lòng bàn tay (Palm connections)
    (5, 9), (9, 13), (13, 17)
]

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


class HandDetector:
    """
    Bộ phát hiện bàn tay và phân loại cử chỉ.
    Tự động tương thích cả MediaPipe 1.x (Tasks API) và MediaPipe 0.10.x.
    """

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
        pinch_threshold_ratio: float = 0.32,
        debounce_frames: int = 3,
    ):
        self.max_num_hands = max_num_hands
        self.pinch_threshold_ratio = pinch_threshold_ratio
        self.debounce_frames = debounce_frames

        # Bộ đệm lọc rung lắc cử chỉ
        self._recent_gesture: GestureType = GestureType.NONE
        self._gesture_frame_counter: int = 0
        self.stable_gesture: GestureType = GestureType.NONE

        # Xác định phiên bản MediaPipe (Tasks API hay Solutions API)
        self.is_tasks_api = False
        self.landmarker = None
        self.legacy_hands = None

        self._init_mediapipe(min_detection_confidence, min_tracking_confidence)

    def _init_mediapipe(self, min_det_conf: float, min_track_conf: float) -> None:
        """Khởi tạo engine MediaPipe phù hợp."""
        import mediapipe as mp

        # Kiểm tra xem có hỗ trợ mp.solutions cũ không
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                print("[Detector] Su dung MediaPipe Solutions API (Legacy).")
                self.legacy_hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=self.max_num_hands,
                    min_detection_confidence=min_det_conf,
                    min_tracking_confidence=min_track_conf,
                )
                self.is_tasks_api = False
                return
            except Exception as e:
                self.legacy_hands = None
                print(
                    f"[Detector] Khong khoi tao duoc Solutions API ({e}). "
                    "Chuyen sang Tasks API."
                )

        # Nếu không có solutions (MediaPipe 1.x), sử dụng Tasks API
        print("[Detector] Su dung MediaPipe 1.x Tasks API (Modern).")
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        # Tìm hoặc tải file mô hình hand_landmarker.task
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, "hand_landmarker.task")

        if not os.path.exists(model_path):
            print("[Detector] Dang tai file mo hinh hand_landmarker.task tu Google...")
            try:
                urllib.request.urlretrieve(MODEL_URL, model_path)
                print("[Detector] Da tai xong mo hinh hand_landmarker.task.")
            except Exception as e:
                raise RuntimeError(
                    f"Khong the tai file mo hinh hand_landmarker.task ({e}). "
                    f"Vui long tai thu cong tu {MODEL_URL} va luu vao {model_path}"
                )

        # Đọc bytes qua Python để tránh lỗi C++ không mở được đường dẫn có ký tự Unicode
        with open(model_path, "rb") as f:
            base_options = python.BaseOptions(model_asset_buffer=f.read())
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=self.max_num_hands,
            min_hand_detection_confidence=min_det_conf,
            min_tracking_confidence=min_track_conf,
            running_mode=vision.RunningMode.IMAGE,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.is_tasks_api = True

    @staticmethod
    def _calc_dist(p1: Tuple[float, float, float], p2: Tuple[float, float, float]) -> float:
        """Tính khoảng cách Euclid 3D giữa 2 điểm landmark."""
        return math.sqrt(
            (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2
        )

    def _classify_raw_gesture(self, landmarks_list: List[Tuple[float, float, float]]) -> Tuple[GestureType, dict]:
        """
        Phân loại cử chỉ từ danh sách 21 tọa độ (x, y, z).
        """
        wrist = landmarks_list[0]
        middle_mcp = landmarks_list[9]
        hand_scale = self._calc_dist(wrist, middle_mcp)
        if hand_scale < 1e-4:
            hand_scale = 1e-4

        # Các điểm mút ngón tay (Tips) và khớp gập (PIPs)
        thumb_tip = landmarks_list[4]
        index_tip = landmarks_list[8]
        index_pip = landmarks_list[6]
        middle_tip = landmarks_list[12]
        middle_pip = landmarks_list[10]
        ring_tip = landmarks_list[16]
        ring_pip = landmarks_list[14]
        pinky_tip = landmarks_list[20]
        pinky_pip = landmarks_list[18]

        # Khoảng cách chuẩn hóa từ ngón cái đến ngón trỏ và ngón giữa
        dist_thumb_index = self._calc_dist(thumb_tip, index_tip) / hand_scale
        dist_thumb_middle = self._calc_dist(thumb_tip, middle_tip) / hand_scale

        # Kiểm tra ngón gập (curled) đối với 4 ngón: ngọn ngón gần cổ tay hơn khớp PIP
        curled_index = self._calc_dist(index_tip, wrist) < self._calc_dist(index_pip, wrist) * 1.05
        curled_middle = self._calc_dist(middle_tip, wrist) < self._calc_dist(middle_pip, wrist) * 1.05
        curled_ring = self._calc_dist(ring_tip, wrist) < self._calc_dist(ring_pip, wrist) * 1.05
        curled_pinky = self._calc_dist(pinky_tip, wrist) < self._calc_dist(pinky_pip, wrist) * 1.05

        metrics = {
            "hand_scale": hand_scale,
            "dist_thumb_index": dist_thumb_index,
            "dist_thumb_middle": dist_thumb_middle,
            "curled_count": sum([curled_index, curled_middle, curled_ring, curled_pinky]),
        }

        # 1. Kiểm tra cử chỉ NẮM TAY (Fist): cả 4 ngón đều gập lại
        if curled_index and curled_middle and curled_ring and curled_pinky:
            return GestureType.FIST, metrics

        # 2. Kiểm tra cử chỉ CHỤM NGÓN
        pinch_index = dist_thumb_index < self.pinch_threshold_ratio
        pinch_middle = dist_thumb_middle < self.pinch_threshold_ratio

        if pinch_index and not pinch_middle:
            return GestureType.PINCH_INDEX, metrics
        elif pinch_middle and not pinch_index:
            return GestureType.PINCH_MIDDLE, metrics
        elif pinch_index and pinch_middle:
            if dist_thumb_index <= dist_thumb_middle:
                return GestureType.PINCH_INDEX, metrics
            else:
                return GestureType.PINCH_MIDDLE, metrics

        # 3. Nếu không nắm và không chụm -> Bàn tay mở (Open/Idle)
        return GestureType.OPEN, metrics

    def process(self, image_rgb: np.ndarray) -> Tuple[GestureType, Optional[List[Tuple[float, float, float]]], dict]:
        """
        Xử lý 1 khung hình RGB:
        Trả về (stable_gesture, landmarks_list, metrics).
        landmarks_list là danh sách 21 tuple (x, y, z) chuẩn hóa [0.0, 1.0].
        """
        raw_landmarks = None

        if self.is_tasks_api:
            import mediapipe as mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            result = self.landmarker.detect(mp_image)
            if result.hand_landmarks and len(result.hand_landmarks) > 0:
                first_hand = result.hand_landmarks[0]
                raw_landmarks = [(p.x, p.y, p.z) for p in first_hand]
        else:
            result = self.legacy_hands.process(image_rgb)
            if result.multi_hand_landmarks and len(result.multi_hand_landmarks) > 0:
                first_hand = result.multi_hand_landmarks[0]
                raw_landmarks = [(p.x, p.y, p.z) for p in first_hand.landmark]

        if not raw_landmarks:
            if self._recent_gesture == GestureType.NONE:
                self._gesture_frame_counter += 1
            else:
                self._recent_gesture = GestureType.NONE
                self._gesture_frame_counter = 1

            if self._gesture_frame_counter >= self.debounce_frames:
                self.stable_gesture = GestureType.NONE

            return self.stable_gesture, None, {}

        raw_gesture, metrics = self._classify_raw_gesture(raw_landmarks)

        # Lọc rung lắc (Debouncing)
        if raw_gesture == self._recent_gesture:
            self._gesture_frame_counter += 1
        else:
            self._recent_gesture = raw_gesture
            self._gesture_frame_counter = 1

        if self._gesture_frame_counter >= self.debounce_frames:
            self.stable_gesture = raw_gesture

        return self.stable_gesture, raw_landmarks, metrics

    def draw_landmarks(self, image_bgr: np.ndarray, landmarks_list: List[Tuple[float, float, float]]) -> None:
        """
        Vẽ khung xương và các điểm kết nối bàn tay thẩm mỹ trực tiếp bằng OpenCV.
        Độc lập với phiên bản MediaPipe và tùy biến màu sắc trực quan:
          - Đường xương: màu Cyan công nghệ cao
          - Điểm khớp: màu trắng / vàng
          - Đầu ngón Trỏ (.): màu Xanh lá
          - Đầu ngón Giữa (-): màu Cam
          - Đầu ngón Cái: màu Vàng
        """
        if not landmarks_list or len(landmarks_list) < 21:
            return

        h, w = image_bgr.shape[:2]
        pts_px = [
            (int(np.clip(p[0] * w, 0, w - 1)), int(np.clip(p[1] * h, 0, h - 1)))
            for p in landmarks_list
        ]

        # 1. Vẽ các đường nối xương bàn tay (Bones)
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                image_bgr,
                pts_px[start_idx],
                pts_px[end_idx],
                (230, 216, 0),  # Cyan
                2,
                cv2.LINE_AA,
            )

        # 2. Vẽ các khớp ngón thông thường (Joints)
        for i, pt in enumerate(pts_px):
            cv2.circle(image_bgr, pt, 4, (240, 240, 240), -1, cv2.LINE_AA)
            cv2.circle(image_bgr, pt, 5, (80, 80, 80), 1, cv2.LINE_AA)

        # 3. Làm nổi bật các đầu ngón đặc biệt phục vụ nhập Morse
        # Ngón cái (Thumb Tip - 4)
        cv2.circle(image_bgr, pts_px[4], 8, (0, 215, 255), -1, cv2.LINE_AA)
        cv2.circle(image_bgr, pts_px[4], 10, (255, 255, 255), 2, cv2.LINE_AA)

        # Ngón trỏ (Index Tip - 8, Chấm '.')
        cv2.circle(image_bgr, pts_px[8], 8, (80, 220, 80), -1, cv2.LINE_AA)
        cv2.circle(image_bgr, pts_px[8], 10, (255, 255, 255), 2, cv2.LINE_AA)

        # Ngón giữa (Middle Tip - 12, Gạch '-')
        cv2.circle(image_bgr, pts_px[12], 8, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.circle(image_bgr, pts_px[12], 10, (255, 255, 255), 2, cv2.LINE_AA)
