"""21-point hand landmark anatomy definitions and OpenCV skeleton visualizer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Mapping, Optional, Tuple

import cv2
import numpy as np
from mediapipe.tasks.python.vision import HandLandmarksConnections

from config import HandTrackingConfig
from modules.hand_detector import DetectedHand, HandDetectionResult, LandmarkPoint


class HandLandmarkID(IntEnum):
    """Canonical MediaPipe 21-point hand landmark indices."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_FINGER_MCP = 5
    INDEX_FINGER_PIP = 6
    INDEX_FINGER_DIP = 7
    INDEX_FINGER_TIP = 8
    MIDDLE_FINGER_MCP = 9
    MIDDLE_FINGER_PIP = 10
    MIDDLE_FINGER_DIP = 11
    MIDDLE_FINGER_TIP = 12
    RING_FINGER_MCP = 13
    RING_FINGER_PIP = 14
    RING_FINGER_DIP = 15
    RING_FINGER_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


FINGERTIP_IDS: Tuple[HandLandmarkID, ...] = (
    HandLandmarkID.THUMB_TIP,
    HandLandmarkID.INDEX_FINGER_TIP,
    HandLandmarkID.MIDDLE_FINGER_TIP,
    HandLandmarkID.RING_FINGER_TIP,
    HandLandmarkID.PINKY_TIP,
)

FINGER_CHAINS: Mapping[str, Tuple[HandLandmarkID, ...]] = {
    "thumb": (
        HandLandmarkID.THUMB_CMC,
        HandLandmarkID.THUMB_MCP,
        HandLandmarkID.THUMB_IP,
        HandLandmarkID.THUMB_TIP,
    ),
    "index": (
        HandLandmarkID.INDEX_FINGER_MCP,
        HandLandmarkID.INDEX_FINGER_PIP,
        HandLandmarkID.INDEX_FINGER_DIP,
        HandLandmarkID.INDEX_FINGER_TIP,
    ),
    "middle": (
        HandLandmarkID.MIDDLE_FINGER_MCP,
        HandLandmarkID.MIDDLE_FINGER_PIP,
        HandLandmarkID.MIDDLE_FINGER_DIP,
        HandLandmarkID.MIDDLE_FINGER_TIP,
    ),
    "ring": (
        HandLandmarkID.RING_FINGER_MCP,
        HandLandmarkID.RING_FINGER_PIP,
        HandLandmarkID.RING_FINGER_DIP,
        HandLandmarkID.RING_FINGER_TIP,
    ),
    "pinky": (
        HandLandmarkID.PINKY_MCP,
        HandLandmarkID.PINKY_PIP,
        HandLandmarkID.PINKY_DIP,
        HandLandmarkID.PINKY_TIP,
    ),
}

# BGR color palette per anatomical finger group for clear dark-theme visualization
FINGER_COLORS_BGR: Mapping[str, Tuple[int, int, int]] = {
    "palm": (190, 190, 200),
    "thumb": (0, 190, 255),     # Amber-gold
    "index": (255, 212, 0),     # Cyan
    "middle": (120, 235, 120),  # Mint green
    "ring": (255, 145, 190),    # Lavender-pink
    "pinky": (110, 130, 255),   # Coral
}

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = tuple(
    (int(conn.start), int(conn.end)) for conn in HandLandmarksConnections.HAND_CONNECTIONS
)


def _group_for_landmark(landmark_id: int) -> str:
    """Return the anatomical finger group name for a landmark index."""
    if landmark_id == HandLandmarkID.WRIST:
        return "palm"
    for finger_name, chain in FINGER_CHAINS.items():
        if landmark_id in chain:
            return finger_name
    return "palm"


def _color_for_connection(start_id: int, end_id: int) -> Tuple[int, int, int]:
    """Choose a consistent BGR color for a skeleton bone connection."""
    start_group = _group_for_landmark(start_id)
    end_group = _group_for_landmark(end_id)
    if start_group == end_group:
        return FINGER_COLORS_BGR[start_group]
    if start_group == "palm" and end_group in FINGER_COLORS_BGR:
        return FINGER_COLORS_BGR[end_group]
    return FINGER_COLORS_BGR["palm"]


@dataclass(frozen=True)
class HandAnatomy:
    """Structured anatomical view over a 21-landmark DetectedHand."""

    hand_index: int
    handedness: str
    handedness_score: float
    wrist: LandmarkPoint
    thumb: Tuple[LandmarkPoint, ...]
    index: Tuple[LandmarkPoint, ...]
    middle: Tuple[LandmarkPoint, ...]
    ring: Tuple[LandmarkPoint, ...]
    pinky: Tuple[LandmarkPoint, ...]
    fingertips: Dict[str, LandmarkPoint]
    bounding_box: Tuple[int, int, int, int]

    @classmethod
    def from_detected_hand(cls, hand: DetectedHand) -> "HandAnatomy":
        """Build an anatomical breakdown from a 21-landmark DetectedHand."""
        if len(hand.landmarks) != 21:
            raise ValueError(
                f"Expected 21 landmarks for HandAnatomy, got {len(hand.landmarks)}."
            )

        lms = hand.landmarks
        return cls(
            hand_index=hand.hand_index,
            handedness=hand.handedness,
            handedness_score=hand.handedness_score,
            wrist=lms[HandLandmarkID.WRIST],
            thumb=tuple(lms[idx] for idx in FINGER_CHAINS["thumb"]),
            index=tuple(lms[idx] for idx in FINGER_CHAINS["index"]),
            middle=tuple(lms[idx] for idx in FINGER_CHAINS["middle"]),
            ring=tuple(lms[idx] for idx in FINGER_CHAINS["ring"]),
            pinky=tuple(lms[idx] for idx in FINGER_CHAINS["pinky"]),
            fingertips={
                "thumb": lms[HandLandmarkID.THUMB_TIP],
                "index": lms[HandLandmarkID.INDEX_FINGER_TIP],
                "middle": lms[HandLandmarkID.MIDDLE_FINGER_TIP],
                "ring": lms[HandLandmarkID.RING_FINGER_TIP],
                "pinky": lms[HandLandmarkID.PINKY_TIP],
            },
            bounding_box=hand.bounding_box,
        )


class HandLandmarkVisualizer:
    """Draws 21-point hand skeletons, finger-coded joints, and tracking overlays."""

    def __init__(self, config: Optional[HandTrackingConfig] = None) -> None:
        self._config = config or HandTrackingConfig()

    def update_config(self, config: HandTrackingConfig) -> None:
        """Update drawing flags dynamically."""
        self._config = config

    def draw(
        self,
        frame_bgr: np.ndarray,
        result: HandDetectionResult,
        primary_hand: Optional[DetectedHand] = None,
        show_landmark_ids: bool = False,
        show_bounding_box: bool = True,
    ) -> np.ndarray:
        """Render all detected hands, connections, and fingertips onto a frame copy."""
        annotated = frame_bgr.copy()
        if not result.has_hands:
            return annotated

        width = result.frame_width
        height = result.frame_height

        for hand in result.hands:
            if len(hand.landmarks) != 21:
                continue

            is_primary = primary_hand is not None and hand.hand_index == primary_hand.hand_index
            pixel_points = [lm.to_pixel(width, height) for lm in hand.landmarks]

            if show_bounding_box:
                self._draw_hand_header(annotated, hand, is_primary=is_primary)

            if self._config.draw_connections:
                line_thickness = 2 if is_primary or primary_hand is None else 1
                for start_idx, end_idx in HAND_CONNECTIONS:
                    color = _color_for_connection(start_idx, end_idx)
                    cv2.line(
                        annotated,
                        pixel_points[start_idx],
                        pixel_points[end_idx],
                        color,
                        line_thickness,
                        cv2.LINE_AA,
                    )

            if self._config.draw_landmarks:
                self._draw_landmark_points(
                    annotated,
                    pixel_points,
                    show_landmark_ids=show_landmark_ids,
                )

        return annotated

    @staticmethod
    def _draw_hand_header(
        canvas: np.ndarray,
        hand: DetectedHand,
        is_primary: bool,
    ) -> None:
        """Render hand bounding box and handedness/confidence badge."""
        x1, y1, x2, y2 = hand.bounding_box
        box_color = (0, 212, 255) if is_primary else (130, 145, 165)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2 if is_primary else 1)

        role_tag = "ACTIVE" if is_primary else "SECONDARY"
        label = f"{hand.handedness} [{role_tag}] {hand.handedness_score:.0%}"
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        badge_y1 = max(0, y1 - text_size[1] - 10)
        badge_y2 = max(text_size[1] + 10, y1)
        badge_x2 = min(canvas.shape[1] - 1, x1 + text_size[0] + 12)
        cv2.rectangle(canvas, (x1, badge_y1), (badge_x2, badge_y2), box_color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 6, badge_y2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (15, 20, 28),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_landmark_points(
        canvas: np.ndarray,
        pixel_points: list[Tuple[int, int]],
        show_landmark_ids: bool,
    ) -> None:
        """Render 21 joint markers with highlighted fingertip halos."""
        tip_set = {int(tip_id) for tip_id in FINGERTIP_IDS}
        for lm_id, (px, py) in enumerate(pixel_points):
            group = _group_for_landmark(lm_id)
            color = FINGER_COLORS_BGR[group]
            if lm_id in tip_set:
                cv2.circle(canvas, (px, py), 8, color, 2, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (px, py), 4, color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 4, (25, 28, 36), 1, cv2.LINE_AA)

            if show_landmark_ids:
                cv2.putText(
                    canvas,
                    str(lm_id),
                    (px + 5, py - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (235, 240, 245),
                    1,
                    cv2.LINE_AA,
                )
