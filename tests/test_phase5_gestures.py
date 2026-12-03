"""Phase 5 tests for multi-feature gesture recognition and temporal validation."""

from __future__ import annotations

from typing import Tuple

from config import GestureConfig
from modules.gesture_recognition import GestureRecognizer, GestureType
from modules.hand_detector import DetectedHand, LandmarkPoint


def _build_pose(pose: str, y_shift: float = 0.0) -> DetectedHand:
    """Construct canonical 21-landmark hand poses for gesture tests."""
    coords: list[Tuple[float, float]] = [
        (0.50, 0.80 + y_shift),  # 0 WRIST
        (0.42, 0.72 + y_shift),  # 1 THUMB_CMC
        (0.36, 0.64 + y_shift),  # 2 THUMB_MCP
        (0.31, 0.56 + y_shift),  # 3 THUMB_IP
        (0.26, 0.48 + y_shift),  # 4 THUMB_TIP
        (0.42, 0.56 + y_shift),  # 5 INDEX_MCP
        (0.42, 0.44 + y_shift),  # 6 INDEX_PIP
        (0.42, 0.34 + y_shift),  # 7 INDEX_DIP
        (0.42, 0.24 + y_shift),  # 8 INDEX_TIP
        (0.49, 0.54 + y_shift),  # 9 MIDDLE_MCP
        (0.49, 0.41 + y_shift),  # 10 MIDDLE_PIP
        (0.49, 0.30 + y_shift),  # 11 MIDDLE_DIP
        (0.49, 0.20 + y_shift),  # 12 MIDDLE_TIP
        (0.56, 0.56 + y_shift),  # 13 RING_MCP
        (0.56, 0.44 + y_shift),  # 14 RING_PIP
        (0.56, 0.34 + y_shift),  # 15 RING_DIP
        (0.56, 0.25 + y_shift),  # 16 RING_TIP
        (0.62, 0.60 + y_shift),  # 17 PINKY_MCP
        (0.63, 0.50 + y_shift),  # 18 PINKY_PIP
        (0.64, 0.42 + y_shift),  # 19 PINKY_DIP
        (0.65, 0.34 + y_shift),  # 20 PINKY_TIP
    ]

    def _curl(mcp_i: int, pip_i: int, dip_i: int, tip_i: int) -> None:
        mx, my = coords[mcp_i]
        coords[pip_i] = (mx, my - 0.03)
        coords[dip_i] = (mx, my + 0.03)
        coords[tip_i] = (mx, my + 0.07)

    if pose == "move":
        coords[3] = (0.43, 0.64 + y_shift)
        coords[4] = (0.49, 0.62 + y_shift)
        _curl(9, 10, 11, 12)
        _curl(13, 14, 15, 16)
        _curl(17, 18, 19, 20)
    elif pose == "left_pinch":
        coords[3] = (0.37, 0.51 + y_shift)
        coords[4] = (0.40, 0.41 + y_shift)
        coords[7] = (0.41, 0.39 + y_shift)
        coords[8] = (0.405, 0.415 + y_shift)
        _curl(9, 10, 11, 12)
        _curl(13, 14, 15, 16)
        _curl(17, 18, 19, 20)
    elif pose == "left_pinch_hysteresis":
        # Slightly wider than pinch_threshold (0.28) but inside release threshold (0.38)
        coords[3] = (0.35, 0.51 + y_shift)
        coords[4] = (0.36, 0.43 + y_shift)
        coords[7] = (0.42, 0.39 + y_shift)
        coords[8] = (0.44, 0.41 + y_shift)
        _curl(9, 10, 11, 12)
        _curl(13, 14, 15, 16)
        _curl(17, 18, 19, 20)
    elif pose == "right_pinch":
        # Index clearly extended, thumb+middle pinched
        coords[3] = (0.43, 0.50 + y_shift)
        coords[4] = (0.48, 0.41 + y_shift)
        coords[11] = (0.49, 0.39 + y_shift)
        coords[12] = (0.485, 0.415 + y_shift)
        _curl(13, 14, 15, 16)
        _curl(17, 18, 19, 20)
    elif pose == "double_pinch":
        coords[3] = (0.39, 0.50 + y_shift)
        coords[4] = (0.44, 0.40 + y_shift)
        coords[7] = (0.43, 0.39 + y_shift)
        coords[8] = (0.435, 0.405 + y_shift)
        coords[11] = (0.46, 0.39 + y_shift)
        coords[12] = (0.45, 0.405 + y_shift)
        _curl(13, 14, 15, 16)
        _curl(17, 18, 19, 20)
    elif pose == "scroll":
        coords[3] = (0.43, 0.64 + y_shift)
        coords[4] = (0.49, 0.62 + y_shift)
        _curl(13, 14, 15, 16)
        _curl(17, 18, 19, 20)
    elif pose == "fist":
        coords[3] = (0.44, 0.64 + y_shift)
        coords[4] = (0.49, 0.62 + y_shift)
        _curl(5, 6, 7, 8)
        _curl(9, 10, 11, 12)
        _curl(13, 14, 15, 16)
        _curl(17, 18, 19, 20)
    elif pose == "open_palm":
        pass

    landmarks = tuple(LandmarkPoint(idx, x, y, 0.0) for idx, (x, y) in enumerate(coords))
    return DetectedHand(
        hand_index=0,
        handedness="Right",
        handedness_score=0.97,
        landmarks=landmarks,
        world_landmarks=(),
        bounding_box=(100, 100, 420, 420),
    )


def test_gesture_recognition_core_postures() -> None:
    """Classifier distinguishes Move, Left Pinch, Right Pinch, Double Pinch, Fist, and Open Palm."""
    cfg = GestureConfig(temporal_window_frames=1)
    recognizer = GestureRecognizer(cfg)

    for pose_name, expected in [
        ("move", GestureType.MOVE_CURSOR),
        ("left_pinch", GestureType.LEFT_PINCH),
        ("right_pinch", GestureType.RIGHT_PINCH),
        ("double_pinch", GestureType.DOUBLE_PINCH),
        ("fist", GestureType.PAUSE_FIST),
        ("open_palm", GestureType.NEUTRAL),
    ]:
        recognizer.reset()
        pred = recognizer.recognize(_build_pose(pose_name))
        assert pred.raw_gesture == expected, f"Expected {expected} for {pose_name}, got {pred.raw_gesture}"
        assert pred.stable_gesture == expected
        if expected != GestureType.NEUTRAL:
            assert pred.confidence >= cfg.min_gesture_confidence


def test_scroll_up_and_scroll_down_detection() -> None:
    """Two-finger vertical motion emits SCROLL_READY, SCROLL_UP, and SCROLL_DOWN accurately."""
    recognizer = GestureRecognizer(GestureConfig(temporal_window_frames=1, scroll_deadzone_norm=0.01))

    p1 = recognizer.recognize(_build_pose("scroll", y_shift=0.00))
    assert p1.raw_gesture == GestureType.SCROLL_READY
    assert p1.scroll_delta == 0.0

    # Moving hand upward (smaller y) scrolls UP (+scroll_delta)
    p_up = recognizer.recognize(_build_pose("scroll", y_shift=-0.05))
    assert p_up.raw_gesture == GestureType.SCROLL_UP
    assert p_up.scroll_delta > 0.0

    # Moving hand downward (larger y) scrolls DOWN (-scroll_delta)
    p_down = recognizer.recognize(_build_pose("scroll", y_shift=0.02))
    assert p_down.raw_gesture == GestureType.SCROLL_DOWN
    assert p_down.scroll_delta < 0.0


def test_left_pinch_hysteresis_and_temporal_smoothing() -> None:
    """Hysteresis maintains LEFT_PINCH smoothly and temporal window rejects 1-frame glitches."""
    recognizer = GestureRecognizer(GestureConfig(temporal_window_frames=3))

    # Establish stable MOVE_CURSOR across 3 frames
    for _ in range(3):
        pred = recognizer.recognize(_build_pose("move"))
    assert pred.stable_gesture == GestureType.MOVE_CURSOR

    # Single noisy frame should not immediately flip stable_gesture
    glitch = recognizer.recognize(_build_pose("fist"))
    assert glitch.raw_gesture == GestureType.PAUSE_FIST
    assert glitch.stable_gesture == GestureType.MOVE_CURSOR

    # Now enter LEFT_PINCH and test hysteresis band
    recognizer.reset()
    for _ in range(3):
        pinch = recognizer.recognize(_build_pose("left_pinch"))
    assert pinch.stable_gesture == GestureType.LEFT_PINCH

    hyst = recognizer.recognize(_build_pose("left_pinch_hysteresis"))
    assert hyst.raw_gesture == GestureType.LEFT_PINCH


def test_no_hand_resets_safely() -> None:
    """Temporary hand disappearance emits NO_HAND cleanly."""
    recognizer = GestureRecognizer(GestureConfig(temporal_window_frames=2))
    recognizer.recognize(_build_pose("move"))
    p1 = recognizer.recognize(None)
    p2 = recognizer.recognize(None)
    assert p1.raw_gesture == GestureType.NO_HAND
    assert p2.stable_gesture == GestureType.NO_HAND
    assert p2.confidence == 0.0
