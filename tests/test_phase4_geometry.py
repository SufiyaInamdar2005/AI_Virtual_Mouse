"""Phase 4 tests for geometric distances, angles, normalization, and finger states."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import pytest

from modules.hand_detector import DetectedHand, LandmarkPoint
from utils.geometry import (
    angle_between_points,
    compute_hand_scale,
    euclidean_distance_2d,
    euclidean_distance_3d,
    extract_hand_geometry,
    normalize_landmarks_to_hand_frame,
)


def _make_hand_from_poses(
    curled: Dict[str, bool] | None = None,
    pinch_thumb_index: bool = False,
    scale: float = 1.0,
    rotate_90_cw: bool = False,
) -> DetectedHand:
    """Generate a configurable 21-landmark hand for geometric verification."""
    curled = curled or {}

    # Base open-palm coordinates centered around (0.5, 0.5)
    base: list[Tuple[float, float]] = [
        (0.50, 0.80),  # 0 WRIST
        (0.42, 0.72),  # 1 THUMB_CMC
        (0.36, 0.64),  # 2 THUMB_MCP
        (0.31, 0.56),  # 3 THUMB_IP
        (0.26, 0.48),  # 4 THUMB_TIP
        (0.42, 0.56),  # 5 INDEX_MCP
        (0.42, 0.44),  # 6 INDEX_PIP
        (0.42, 0.34),  # 7 INDEX_DIP
        (0.42, 0.24),  # 8 INDEX_TIP
        (0.49, 0.54),  # 9 MIDDLE_MCP
        (0.49, 0.41),  # 10 MIDDLE_PIP
        (0.49, 0.30),  # 11 MIDDLE_DIP
        (0.49, 0.20),  # 12 MIDDLE_TIP
        (0.56, 0.56),  # 13 RING_MCP
        (0.56, 0.44),  # 14 RING_PIP
        (0.56, 0.34),  # 15 RING_DIP
        (0.56, 0.25),  # 16 RING_TIP
        (0.62, 0.60),  # 17 PINKY_MCP
        (0.63, 0.50),  # 18 PINKY_PIP
        (0.64, 0.42),  # 19 PINKY_DIP
        (0.65, 0.34),  # 20 PINKY_TIP
    ]

    if curled.get("thumb", False):
        base[3] = (0.43, 0.64)
        base[4] = (0.49, 0.62)  # Tucked across palm toward middle MCP

    finger_ranges = {
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }
    for name, (mcp_i, pip_i, dip_i, tip_i) in finger_ranges.items():
        if curled.get(name, False):
            mx, my = base[mcp_i]
            base[pip_i] = (mx, my - 0.04)
            base[dip_i] = (mx, my + 0.03)
            base[tip_i] = (mx, my + 0.08)

    if pinch_thumb_index:
        base[4] = (0.39, 0.41)
        base[8] = (0.395, 0.415)

    transformed: list[LandmarkPoint] = []
    for idx, (x, y) in enumerate(base):
        dx = (x - 0.50) * scale
        dy = (y - 0.50) * scale
        if rotate_90_cw:
            dx, dy = -dy, dx
        transformed.append(LandmarkPoint(idx, 0.50 + dx, 0.50 + dy, 0.0))

    return DetectedHand(
        hand_index=0,
        handedness="Right",
        handedness_score=0.98,
        landmarks=tuple(transformed),
        world_landmarks=(),
        bounding_box=(100, 100, 400, 400),
    )


def test_euclidean_and_angle_primitives() -> None:
    """Verify 2D/3D Euclidean distance and interior angle computations."""
    p0 = LandmarkPoint(0, 0.0, 0.0, 0.0)
    p1 = LandmarkPoint(1, 0.3, 0.4, 0.0)
    p2 = LandmarkPoint(2, 0.3, 0.4, 1.2)

    assert math.isclose(euclidean_distance_2d(p0, p1), 0.5, rel_tol=1e-6)
    assert math.isclose(euclidean_distance_3d(p0, p2), 1.3, rel_tol=1e-6)

    # 90-degree corner at origin
    assert math.isclose(angle_between_points((1.0, 0.0), (0.0, 0.0), (0.0, 1.0)), 90.0, abs_tol=1e-5)
    # Straight 180-degree line
    assert math.isclose(angle_between_points((0.0, 0.0), (0.5, 0.0), (1.0, 0.0)), 180.0, abs_tol=1e-5)
    # Degenerate zero-length vector safely returns 0.0
    assert angle_between_points((0.5, 0.5), (0.5, 0.5), (1.0, 0.5)) == 0.0


def test_finger_extension_patterns() -> None:
    """Detect open palm, pointer-only, two-finger, and closed-fist poses."""
    open_palm = extract_hand_geometry(_make_hand_from_poses())
    assert open_palm.finger_states.as_tuple() == (True, True, True, True, True)
    assert open_palm.finger_states.extended_count == 5

    pointer = extract_hand_geometry(
        _make_hand_from_poses(curled={"thumb": True, "middle": True, "ring": True, "pinky": True})
    )
    assert pointer.finger_states.as_tuple() == (False, True, False, False, False)
    assert pointer.finger_states.compact_label() == "T:0 I:1 M:0 R:0 P:0"

    two_finger = extract_hand_geometry(
        _make_hand_from_poses(curled={"thumb": True, "ring": True, "pinky": True})
    )
    assert two_finger.finger_states.as_tuple() == (False, True, True, False, False)

    fist = extract_hand_geometry(
        _make_hand_from_poses(curled={"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True})
    )
    assert fist.finger_states.as_tuple() == (False, False, False, False, False)
    assert fist.finger_states.extended_count == 0


def test_scale_and_orientation_invariance() -> None:
    """Normalized distances and finger states stay consistent across camera distances & rotation."""
    near_hand = extract_hand_geometry(_make_hand_from_poses(scale=1.4, pinch_thumb_index=True))
    far_hand = extract_hand_geometry(_make_hand_from_poses(scale=0.6, pinch_thumb_index=True))

    assert math.isclose(
        near_hand.normalized_distances["thumb_index"],
        far_hand.normalized_distances["thumb_index"],
        rel_tol=1e-4,
    )
    assert near_hand.normalized_distances["thumb_index"] < 0.15

    # Rotated 90 degrees clockwise still accurately identifies index+middle extended
    rotated = extract_hand_geometry(
        _make_hand_from_poses(curled={"thumb": True, "ring": True, "pinky": True}, rotate_90_cw=True)
    )
    assert rotated.finger_states.index is True
    assert rotated.finger_states.middle is True
    assert rotated.finger_states.ring is False
    assert rotated.finger_states.pinky is False


def test_landmark_frame_normalization_and_validation() -> None:
    """Normalized landmark frame puts wrist at origin and rejects invalid landmark counts."""
    hand = _make_hand_from_poses(scale=1.2)
    normalized = normalize_landmarks_to_hand_frame(hand.landmarks)
    assert len(normalized) == 21
    assert normalized[0] == (0.0, 0.0, 0.0)
    assert compute_hand_scale(hand.landmarks) > 0.0

    with pytest.raises(ValueError):
        compute_hand_scale(hand.landmarks[:10])
