"""Intelligent multi-feature hand gesture recognition with temporal validation."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, Optional, Tuple

from config import GestureConfig
from modules.hand_detector import DetectedHand
from modules.hand_landmarks import HandLandmarkID
from utils.geometry import (
    HandGeometryFeatures,
    euclidean_distance_2d,
    extract_hand_geometry,
)


class GestureType(str, Enum):
    """Canonical recognized hand postures and motion intents."""

    NO_HAND = "NO_HAND"
    NEUTRAL = "NEUTRAL"
    MOVE_CURSOR = "MOVE_CURSOR"
    LEFT_PINCH = "LEFT_PINCH"
    RIGHT_PINCH = "RIGHT_PINCH"
    DOUBLE_PINCH = "DOUBLE_PINCH"
    SCROLL_READY = "SCROLL_READY"
    SCROLL_UP = "SCROLL_UP"
    SCROLL_DOWN = "SCROLL_DOWN"
    PAUSE_FIST = "PAUSE_FIST"


@dataclass(frozen=True)
class GesturePrediction:
    """Output of the gesture classifier including raw, stabilized, and scroll telemetry."""

    raw_gesture: GestureType
    stable_gesture: GestureType
    confidence: float
    stability_score: float
    scroll_delta: float
    geometry: Optional[HandGeometryFeatures]
    handedness: str = "None"
    reason: str = ""

    @property
    def is_confident(self) -> bool:
        """Return True if the prediction meets non-zero confidence."""
        return self.confidence > 0.0 and self.stable_gesture != GestureType.NO_HAND


def _clamp01(value: float) -> float:
    """Clamp a float into [0.0, 1.0]."""
    return max(0.0, min(1.0, float(value)))


class GestureRecognizer:
    """Scale-normalized, temporally smoothed gesture classification engine."""

    def __init__(self, config: Optional[GestureConfig] = None) -> None:
        self._config = config or GestureConfig()
        self._config.validate()

        self._history: Deque[GestureType] = deque(maxlen=self._config.temporal_window_frames)
        self._stable_gesture: GestureType = GestureType.NO_HAND
        self._prev_scroll_y: Optional[float] = None
        self._was_left_pinching: bool = False

    def update_config(self, config: GestureConfig) -> None:
        """Apply updated gesture thresholds and resize temporal voting window if needed."""
        config.validate()
        old_window = self._config.temporal_window_frames
        self._config = config
        if config.temporal_window_frames != old_window:
            recent = list(self._history)[-config.temporal_window_frames :]
            self._history = deque(recent, maxlen=config.temporal_window_frames)

    def reset(self) -> None:
        """Clear temporal history, scroll baseline, and hysteresis state."""
        self._history.clear()
        self._stable_gesture = GestureType.NO_HAND
        self._prev_scroll_y = None
        self._was_left_pinching = False

    def recognize(self, hand: Optional[DetectedHand]) -> GesturePrediction:
        """Classify a single frame's hand landmarks with temporal stabilization."""
        if hand is None:
            self._prev_scroll_y = None
            self._was_left_pinching = False
            self._history.append(GestureType.NO_HAND)
            stable, stability = self._compute_stable_gesture(GestureType.NO_HAND)
            return GesturePrediction(
                raw_gesture=GestureType.NO_HAND,
                stable_gesture=stable,
                confidence=0.0,
                stability_score=stability,
                scroll_delta=0.0,
                geometry=None,
                handedness="None",
                reason="No hand detected",
            )

        geom = extract_hand_geometry(hand)
        raw_gesture, confidence, scroll_delta, reason = self._classify_frame(hand, geom)

        # Instantaneous gestures like scroll motion keep their directional intent cleanly
        vote_gesture = raw_gesture
        self._history.append(vote_gesture)
        stable_gesture, stability = self._compute_stable_gesture(raw_gesture)

        # Require minimum confidence before accepting an active action gesture
        if confidence < self._config.min_gesture_confidence and raw_gesture not in (
            GestureType.NO_HAND,
            GestureType.NEUTRAL,
        ):
            stable_gesture = GestureType.NEUTRAL

        return GesturePrediction(
            raw_gesture=raw_gesture,
            stable_gesture=stable_gesture,
            confidence=round(_clamp01(confidence), 3),
            stability_score=round(_clamp01(stability), 3),
            scroll_delta=scroll_delta,
            geometry=geom,
            handedness=hand.handedness,
            reason=reason,
        )

    def _classify_frame(
        self,
        hand: DetectedHand,
        geom: HandGeometryFeatures,
    ) -> Tuple[GestureType, float, float, str]:
        """Classify instantaneous hand geometry into a GestureType + confidence."""
        cfg = self._config
        fs = geom.finger_states
        dists = geom.normalized_distances
        lms = hand.landmarks
        wrist = lms[HandLandmarkID.WRIST]

        index_reaching = euclidean_distance_2d(
            wrist, lms[HandLandmarkID.INDEX_FINGER_TIP]
        ) > euclidean_distance_2d(wrist, lms[HandLandmarkID.INDEX_FINGER_MCP]) * 1.10
        middle_reaching = euclidean_distance_2d(
            wrist, lms[HandLandmarkID.MIDDLE_FINGER_TIP]
        ) > euclidean_distance_2d(wrist, lms[HandLandmarkID.MIDDLE_FINGER_MCP]) * 1.10

        d_ti = dists["thumb_index"]
        d_tm = dists["thumb_middle"]
        d_im = dists["index_middle"]
        triple_max = dists["thumb_index_middle_max"]

        # 1. DOUBLE CLICK: Thumb + Index + Middle all pinched together; ring & pinky curled
        if (
            triple_max <= cfg.double_click_threshold_norm
            and (index_reaching or middle_reaching)
            and not fs.ring
            and not fs.pinky
        ):
            self._prev_scroll_y = None
            self._was_left_pinching = False
            margin = (cfg.double_click_threshold_norm - triple_max) / max(
                cfg.double_click_threshold_norm, 1e-4
            )
            conf = 0.78 + 0.22 * _clamp01(margin)
            return GestureType.DOUBLE_PINCH, conf, 0.0, "Thumb+Index+Middle triple pinch"

        # 2. LEFT PINCH (Click / Drag): Thumb + Index pinch with hysteresis; middle not pinched
        left_thresh = (
            cfg.pinch_release_threshold_norm
            if self._was_left_pinching
            else cfg.pinch_threshold_norm
        )
        if (
            d_ti <= left_thresh
            and index_reaching
            and d_tm > d_ti * 1.20
            and not fs.ring
            and not fs.pinky
        ):
            self._prev_scroll_y = None
            self._was_left_pinching = True
            margin = (left_thresh - d_ti) / max(left_thresh, 1e-4)
            conf = 0.80 + 0.20 * _clamp01(margin)
            return GestureType.LEFT_PINCH, conf, 0.0, "Thumb+Index pinch"

        self._was_left_pinching = False

        # 3. RIGHT PINCH: Thumb + Middle pinch while index remains separated & extended
        if (
            d_tm <= cfg.right_click_threshold_norm
            and middle_reaching
            and d_ti > cfg.pinch_threshold_norm * 1.15
            and fs.index
            and not fs.ring
            and not fs.pinky
        ):
            self._prev_scroll_y = None
            margin = (cfg.right_click_threshold_norm - d_tm) / max(
                cfg.right_click_threshold_norm, 1e-4
            )
            conf = 0.78 + 0.22 * _clamp01(margin)
            return GestureType.RIGHT_PINCH, conf, 0.0, "Thumb+Middle pinch"

        # 4. SCROLL MODE: Index + Middle extended, Ring + Pinky curled
        if fs.index and fs.middle and not fs.ring and not fs.pinky and d_ti > cfg.pinch_threshold_norm:
            mid_y = 0.5 * (geom.index_tip.y + geom.middle_tip.y)
            scroll_delta = 0.0
            gesture = GestureType.SCROLL_READY
            reason = "Two-finger scroll posture"

            if self._prev_scroll_y is not None:
                dy = mid_y - self._prev_scroll_y
                if abs(dy) > cfg.scroll_deadzone_norm:
                    # Moving fingertips upward (dy < 0) scrolls UP (+delta)
                    scroll_delta = -dy * cfg.scroll_sensitivity
                    if dy < 0:
                        gesture = GestureType.SCROLL_UP
                        reason = "Two-finger upward motion"
                    else:
                        gesture = GestureType.SCROLL_DOWN
                        reason = "Two-finger downward motion"
            self._prev_scroll_y = mid_y

            # Confidence increases when index and middle angles are strongly extended
            ext_score = min(
                geom.finger_angles_deg["index"] / 180.0,
                geom.finger_angles_deg["middle"] / 180.0,
            )
            spread_bonus = 0.1 if d_im < 0.65 else 0.05
            conf = _clamp01(0.65 + 0.25 * ext_score + spread_bonus)
            return gesture, conf, scroll_delta, reason

        self._prev_scroll_y = None

        # 5. MOVE CURSOR: Index extended alone (middle, ring, pinky curled)
        if fs.index and not fs.middle and not fs.ring and not fs.pinky:
            index_angle_score = _clamp01((geom.finger_angles_deg["index"] - 140.0) / 40.0)
            pinch_clearance = _clamp01((d_ti - cfg.pinch_threshold_norm) / 0.35)
            conf = 0.75 + 0.15 * index_angle_score + 0.10 * pinch_clearance
            return GestureType.MOVE_CURSOR, conf, 0.0, "Index pointer extended"

        # 6. PAUSE CONTROL: Closed fist (all 5 fingers curled, no pinch)
        if not fs.thumb and not fs.index and not fs.middle and not fs.ring and not fs.pinky:
            avg_curl = sum(geom.finger_angles_deg.values()) / 5.0
            curl_score = _clamp01((150.0 - avg_curl) / 70.0)
            conf = 0.78 + 0.22 * curl_score
            return GestureType.PAUSE_FIST, conf, 0.0, "Closed fist pause posture"

        # 7. NEUTRAL / OPEN PALM / TRANSITION
        return GestureType.NEUTRAL, 0.60, 0.0, "Neutral / open hand posture"

    def _compute_stable_gesture(self, latest_raw: GestureType) -> Tuple[GestureType, float]:
        """Compute majority-voted gesture across the temporal buffer."""
        if not self._history:
            self._stable_gesture = latest_raw
            return latest_raw, 1.0

        counts: Dict[GestureType, int] = Counter(self._history)
        top_gesture, top_count = counts.most_common(1)[0]
        window_len = len(self._history)
        stability = top_count / window_len

        # Require strict majority to switch away from current stable gesture
        if top_count >= max(1, (window_len // 2) + 1):
            self._stable_gesture = top_gesture
        elif latest_raw == GestureType.NO_HAND and counts.get(GestureType.NO_HAND, 0) == window_len:
            self._stable_gesture = GestureType.NO_HAND

        return self._stable_gesture, stability
