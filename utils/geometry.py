"""Geometric calculations, scale normalization, and finger extension tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterable, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from modules.hand_detector import DetectedHand, LandmarkPoint

_EPSILON = 1e-6

# Canonical MediaPipe 21-point landmark indices (kept local so utils stays acyclic)
_WRIST = 0
_THUMB_CMC = 1
_THUMB_MCP = 2
_THUMB_IP = 3
_THUMB_TIP = 4
_INDEX_MCP = 5
_INDEX_PIP = 6
_INDEX_DIP = 7
_INDEX_TIP = 8
_MIDDLE_MCP = 9
_MIDDLE_PIP = 10
_MIDDLE_DIP = 11
_MIDDLE_TIP = 12
_RING_MCP = 13
_RING_PIP = 14
_RING_DIP = 15
_RING_TIP = 16
_PINKY_MCP = 17
_PINKY_PIP = 18
_PINKY_DIP = 19
_PINKY_TIP = 20


@dataclass(frozen=True)
class FingerStates:
    """Boolean extension state for all five fingers."""

    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    @property
    def extended_count(self) -> int:
        """Return total number of extended fingers (0..5)."""
        return sum(self.as_tuple())

    def as_tuple(self) -> Tuple[bool, bool, bool, bool, bool]:
        """Return extension flags in (thumb, index, middle, ring, pinky) order."""
        return (self.thumb, self.index, self.middle, self.ring, self.pinky)

    def as_dict(self) -> Dict[str, bool]:
        """Return extension flags keyed by finger name."""
        return {
            "thumb": self.thumb,
            "index": self.index,
            "middle": self.middle,
            "ring": self.ring,
            "pinky": self.pinky,
        }

    def compact_label(self) -> str:
        """Format a compact status string such as 'T:0 I:1 M:1 R:0 P:0'."""
        return (
            f"T:{int(self.thumb)} I:{int(self.index)} "
            f"M:{int(self.middle)} R:{int(self.ring)} P:{int(self.pinky)}"
        )


@dataclass(frozen=True)
class HandGeometryFeatures:
    """Scale-normalized geometric measurements extracted from a 21-landmark hand."""

    hand_scale: float
    finger_states: FingerStates
    finger_angles_deg: Dict[str, float]
    normalized_distances: Dict[str, float]
    palm_center: Tuple[float, float]
    thumb_tip: LandmarkPoint
    index_tip: LandmarkPoint
    middle_tip: LandmarkPoint
    ring_tip: LandmarkPoint
    pinky_tip: LandmarkPoint


def _extract_xy(point: LandmarkPoint | Tuple[float, float]) -> Tuple[float, float]:
    """Extract (x, y) from either a LandmarkPoint-like object or a 2-tuple."""
    if isinstance(point, tuple):
        return float(point[0]), float(point[1])
    return float(point.x), float(point.y)


def euclidean_distance_2d(
    p1: LandmarkPoint | Tuple[float, float],
    p2: LandmarkPoint | Tuple[float, float],
) -> float:
    """Compute 2D Euclidean distance between two landmarks or (x, y) coordinates."""
    x1, y1 = _extract_xy(p1)
    x2, y2 = _extract_xy(p2)
    return float(math.hypot(x2 - x1, y2 - y1))


def euclidean_distance_3d(p1: LandmarkPoint, p2: LandmarkPoint) -> float:
    """Compute 3D Euclidean distance between two LandmarkPoints."""
    return float(math.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2 + (p2.z - p1.z) ** 2))


def angle_between_points(
    a: LandmarkPoint | Tuple[float, float],
    b: LandmarkPoint | Tuple[float, float],
    c: LandmarkPoint | Tuple[float, float],
) -> float:
    """Compute interior angle ABC in degrees [0, 180] centered at vertex B."""
    ax, ay = _extract_xy(a)
    bx, by = _extract_xy(b)
    cx, cy = _extract_xy(c)

    ba = np.array([ax - bx, ay - by], dtype=np.float64)
    bc = np.array([cx - bx, cy - by], dtype=np.float64)
    norm_product = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if norm_product < _EPSILON:
        return 0.0

    cosine = float(np.dot(ba, bc) / norm_product)
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(math.degrees(math.acos(cosine)))


def compute_hand_scale(landmarks: Sequence[LandmarkPoint]) -> float:
    """Compute a camera-distance-invariant reference palm scale from 21 landmarks."""
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 landmarks, got {len(landmarks)}.")

    wrist = landmarks[_WRIST]
    middle_mcp = landmarks[_MIDDLE_MCP]
    index_mcp = landmarks[_INDEX_MCP]
    pinky_mcp = landmarks[_PINKY_MCP]

    palm_length = euclidean_distance_2d(wrist, middle_mcp)
    palm_width = euclidean_distance_2d(index_mcp, pinky_mcp)
    return max(palm_length, palm_width, _EPSILON)


def normalize_landmarks_to_hand_frame(
    landmarks: Sequence[LandmarkPoint],
) -> Tuple[Tuple[float, float, float], ...]:
    """Translate landmarks relative to wrist (0) and normalize by palm scale."""
    scale = compute_hand_scale(landmarks)
    wrist = landmarks[_WRIST]
    return tuple(
        (
            (lm.x - wrist.x) / scale,
            (lm.y - wrist.y) / scale,
            (lm.z - wrist.z) / scale,
        )
        for lm in landmarks
    )


def compute_palm_center(landmarks: Sequence[LandmarkPoint]) -> Tuple[float, float]:
    """Return normalized (x, y) centroid of wrist and base MCP joints."""
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 landmarks, got {len(landmarks)}.")
    palm_ids = (
        _WRIST,
        _INDEX_MCP,
        _MIDDLE_MCP,
        _RING_MCP,
        _PINKY_MCP,
    )
    xs = [landmarks[idx].x for idx in palm_ids]
    ys = [landmarks[idx].y for idx in palm_ids]
    return float(sum(xs) / len(xs)), float(sum(ys) / len(ys))


def _is_non_thumb_extended(
    landmarks: Sequence[LandmarkPoint],
    mcp_id: int,
    pip_id: int,
    dip_id: int,
    tip_id: int,
) -> Tuple[bool, float]:
    """Evaluate extension for index, middle, ring, or pinky orientation-agnostically."""
    wrist = landmarks[_WRIST]
    mcp = landmarks[mcp_id]
    pip = landmarks[pip_id]
    dip = landmarks[dip_id]
    tip = landmarks[tip_id]

    pip_angle = angle_between_points(mcp, pip, tip)
    dip_angle = angle_between_points(pip, dip, tip)
    avg_angle = 0.6 * pip_angle + 0.4 * dip_angle

    wrist_to_tip = euclidean_distance_2d(wrist, tip)
    wrist_to_pip = euclidean_distance_2d(wrist, pip)
    radial_ratio = wrist_to_tip / max(wrist_to_pip, _EPSILON)

    is_extended = avg_angle >= 145.0 and radial_ratio >= 1.12
    return is_extended, pip_angle


def _is_thumb_extended(
    landmarks: Sequence[LandmarkPoint],
    hand_scale: float,
) -> Tuple[bool, float]:
    """Evaluate thumb extension independent of left/right handedness or mirror mode."""
    cmc = landmarks[_THUMB_CMC]
    mcp = landmarks[_THUMB_MCP]
    ip = landmarks[_THUMB_IP]
    tip = landmarks[_THUMB_TIP]
    index_mcp = landmarks[_INDEX_MCP]
    pinky_mcp = landmarks[_PINKY_MCP]

    thumb_angle = angle_between_points(cmc, mcp, tip)
    ip_angle = angle_between_points(mcp, ip, tip)
    tip_to_pinky_mcp = euclidean_distance_2d(tip, pinky_mcp) / hand_scale
    tip_to_index_mcp = euclidean_distance_2d(tip, index_mcp) / hand_scale

    is_extended = (
        min(thumb_angle, ip_angle) >= 135.0
        and tip_to_pinky_mcp >= 0.85
        and tip_to_index_mcp >= 0.38
    )
    return is_extended, thumb_angle


def extract_hand_geometry(hand: DetectedHand) -> HandGeometryFeatures:
    """Compute normalized distances, joint angles, and finger states for a hand."""
    lms = hand.landmarks
    scale = compute_hand_scale(lms)

    thumb_ext, thumb_ang = _is_thumb_extended(lms, scale)
    index_ext, index_ang = _is_non_thumb_extended(
        lms,
        _INDEX_MCP,
        _INDEX_PIP,
        _INDEX_DIP,
        _INDEX_TIP,
    )
    middle_ext, middle_ang = _is_non_thumb_extended(
        lms,
        _MIDDLE_MCP,
        _MIDDLE_PIP,
        _MIDDLE_DIP,
        _MIDDLE_TIP,
    )
    ring_ext, ring_ang = _is_non_thumb_extended(
        lms,
        _RING_MCP,
        _RING_PIP,
        _RING_DIP,
        _RING_TIP,
    )
    pinky_ext, pinky_ang = _is_non_thumb_extended(
        lms,
        _PINKY_MCP,
        _PINKY_PIP,
        _PINKY_DIP,
        _PINKY_TIP,
    )

    thumb_tip = lms[_THUMB_TIP]
    index_tip = lms[_INDEX_TIP]
    middle_tip = lms[_MIDDLE_TIP]
    ring_tip = lms[_RING_TIP]
    pinky_tip = lms[_PINKY_TIP]

    d_ti = euclidean_distance_2d(thumb_tip, index_tip) / scale
    d_tm = euclidean_distance_2d(thumb_tip, middle_tip) / scale
    d_tr = euclidean_distance_2d(thumb_tip, ring_tip) / scale
    d_tp = euclidean_distance_2d(thumb_tip, pinky_tip) / scale
    d_im = euclidean_distance_2d(index_tip, middle_tip) / scale
    d_mr = euclidean_distance_2d(middle_tip, ring_tip) / scale
    d_rp = euclidean_distance_2d(ring_tip, pinky_tip) / scale
    triple_pinch_max = max(d_ti, d_tm, d_im)

    return HandGeometryFeatures(
        hand_scale=scale,
        finger_states=FingerStates(
            thumb=thumb_ext,
            index=index_ext,
            middle=middle_ext,
            ring=ring_ext,
            pinky=pinky_ext,
        ),
        finger_angles_deg={
            "thumb": round(thumb_ang, 2),
            "index": round(index_ang, 2),
            "middle": round(middle_ang, 2),
            "ring": round(ring_ang, 2),
            "pinky": round(pinky_ang, 2),
        },
        normalized_distances={
            "thumb_index": d_ti,
            "thumb_middle": d_tm,
            "thumb_ring": d_tr,
            "thumb_pinky": d_tp,
            "index_middle": d_im,
            "middle_ring": d_mr,
            "ring_pinky": d_rp,
            "thumb_index_middle_max": triple_pinch_max,
        },
        palm_center=compute_palm_center(lms),
        thumb_tip=thumb_tip,
        index_tip=index_tip,
        middle_tip=middle_tip,
        ring_tip=ring_tip,
        pinky_tip=pinky_tip,
    )


def mean_point(points: Iterable[Tuple[float, float]]) -> Tuple[float, float]:
    """Compute arithmetic mean of 2D points, returning (0.0, 0.0) if empty."""
    pts = list(points)
    if not pts:
        return 0.0, 0.0
    return (
        sum(p[0] for p in pts) / len(pts),
        sum(p[1] for p in pts) / len(pts),
    )
