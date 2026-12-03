"""Phase 3 tests for 21-point hand landmark anatomy and skeleton visualization."""

from __future__ import annotations

import numpy as np
import pytest

from config import HandTrackingConfig
from modules.hand_detector import DetectedHand, HandDetectionResult, LandmarkPoint
from modules.hand_landmarks import (
    FINGER_CHAINS,
    FINGERTIP_IDS,
    HAND_CONNECTIONS,
    HandAnatomy,
    HandLandmarkID,
    HandLandmarkVisualizer,
)


def _build_synthetic_hand(hand_index: int = 0, handedness: str = "Right", offset_x: float = 0.0) -> DetectedHand:
    """Create a realistic 21-landmark hand layout in normalized coordinates."""
    coords = [
        (0.40 + offset_x, 0.80),  # 0: WRIST
        (0.35 + offset_x, 0.72),  # 1: THUMB_CMC
        (0.31 + offset_x, 0.64),  # 2: THUMB_MCP
        (0.28 + offset_x, 0.56),  # 3: THUMB_IP
        (0.26 + offset_x, 0.48),  # 4: THUMB_TIP
        (0.36 + offset_x, 0.58),  # 5: INDEX_FINGER_MCP
        (0.36 + offset_x, 0.46),  # 6: INDEX_FINGER_PIP
        (0.36 + offset_x, 0.36),  # 7: INDEX_FINGER_DIP
        (0.36 + offset_x, 0.26),  # 8: INDEX_FINGER_TIP
        (0.41 + offset_x, 0.56),  # 9: MIDDLE_FINGER_MCP
        (0.41 + offset_x, 0.43),  # 10: MIDDLE_FINGER_PIP
        (0.41 + offset_x, 0.32),  # 11: MIDDLE_FINGER_DIP
        (0.41 + offset_x, 0.22),  # 12: MIDDLE_FINGER_TIP
        (0.46 + offset_x, 0.58),  # 13: RING_FINGER_MCP
        (0.46 + offset_x, 0.46),  # 14: RING_FINGER_PIP
        (0.46 + offset_x, 0.36),  # 15: RING_FINGER_DIP
        (0.46 + offset_x, 0.27),  # 16: RING_FINGER_TIP
        (0.51 + offset_x, 0.62),  # 17: PINKY_MCP
        (0.52 + offset_x, 0.52),  # 18: PINKY_PIP
        (0.53 + offset_x, 0.44),  # 19: PINKY_DIP
        (0.54 + offset_x, 0.36),  # 20: PINKY_TIP
    ]
    landmarks = tuple(LandmarkPoint(idx, x, y, 0.0) for idx, (x, y) in enumerate(coords))
    return DetectedHand(
        hand_index=hand_index,
        handedness=handedness,
        handedness_score=0.96,
        landmarks=landmarks,
        world_landmarks=(),
        bounding_box=(int((0.24 + offset_x) * 640), 90, int((0.56 + offset_x) * 640), 400),
    )


def test_landmark_enum_and_fingertip_definitions() -> None:
    """Verify all 21 landmark indices, fingertip IDs, and skeleton edges are valid."""
    assert len(HandLandmarkID) == 21
    assert [int(lm) for lm in HandLandmarkID] == list(range(21))
    assert tuple(int(tip) for tip in FINGERTIP_IDS) == (4, 8, 12, 16, 20)
    assert len(HAND_CONNECTIONS) == 21
    assert set(FINGER_CHAINS.keys()) == {"thumb", "index", "middle", "ring", "pinky"}


def test_hand_anatomy_extracts_all_finger_chains() -> None:
    """HandAnatomy should decompose a 21-landmark hand into wrist and 5 finger chains."""
    hand = _build_synthetic_hand()
    anatomy = HandAnatomy.from_detected_hand(hand)

    assert anatomy.wrist.id == 0
    assert [pt.id for pt in anatomy.thumb] == [1, 2, 3, 4]
    assert [pt.id for pt in anatomy.index] == [5, 6, 7, 8]
    assert [pt.id for pt in anatomy.middle] == [9, 10, 11, 12]
    assert [pt.id for pt in anatomy.ring] == [13, 14, 15, 16]
    assert [pt.id for pt in anatomy.pinky] == [17, 18, 19, 20]
    assert anatomy.fingertips["thumb"].id == 4
    assert anatomy.fingertips["index"].id == 8
    assert anatomy.fingertips["middle"].id == 12
    assert anatomy.fingertips["ring"].id == 16
    assert anatomy.fingertips["pinky"].id == 20


def test_hand_anatomy_rejects_incomplete_landmarks() -> None:
    """HandAnatomy.from_detected_hand must reject hands without all 21 landmarks."""
    incomplete = DetectedHand(
        hand_index=0,
        handedness="Right",
        handedness_score=0.9,
        landmarks=tuple(LandmarkPoint(i, 0.5, 0.5, 0.0) for i in range(10)),
        world_landmarks=(),
        bounding_box=(0, 0, 100, 100),
    )
    with pytest.raises(ValueError):
        HandAnatomy.from_detected_hand(incomplete)


def test_visualizer_renders_skeleton_without_mutating_source() -> None:
    """HandLandmarkVisualizer should draw connections and landmarks onto a copy."""
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    right = _build_synthetic_hand(hand_index=0, handedness="Right", offset_x=0.0)
    left = _build_synthetic_hand(hand_index=1, handedness="Left", offset_x=0.25)

    result = HandDetectionResult(
        hands=(right, left),
        inference_time_ms=4.5,
        timestamp_ms=10,
        frame_width=640,
        frame_height=480,
    )
    visualizer = HandLandmarkVisualizer(HandTrackingConfig(draw_landmarks=True, draw_connections=True))
    rendered = visualizer.draw(canvas, result, primary_hand=right, show_landmark_ids=True)

    assert rendered.shape == canvas.shape
    assert np.count_nonzero(canvas) == 0  # Original frame untouched
    assert np.count_nonzero(rendered) > 0  # Skeleton, badges, and joints drawn


def test_visualizer_handles_disappearance_and_toggle_flags() -> None:
    """Visualizer handles empty results (tracking loss) and respects draw toggles."""
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    empty_result = HandDetectionResult(
        hands=(),
        inference_time_ms=2.0,
        timestamp_ms=20,
        frame_width=640,
        frame_height=480,
    )
    visualizer = HandLandmarkVisualizer(HandTrackingConfig(draw_landmarks=False, draw_connections=False))
    empty_out = visualizer.draw(canvas, empty_result)
    assert np.array_equal(empty_out, canvas)

    hand = _build_synthetic_hand()
    one_hand_result = HandDetectionResult(
        hands=(hand,),
        inference_time_ms=3.0,
        timestamp_ms=30,
        frame_width=640,
        frame_height=480,
    )
    no_box_no_draw = visualizer.draw(canvas, one_hand_result, show_bounding_box=False)
    assert np.array_equal(no_box_no_draw, canvas)
