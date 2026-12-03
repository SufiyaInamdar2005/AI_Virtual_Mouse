"""Real-time hand detection powered by MediaPipe Tasks HandLandmarker."""

from __future__ import annotations

import logging
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from config import HAND_LANDMARKER_MODEL_URL, HandTrackingConfig

logger = logging.getLogger(__name__)


class HandDetectorError(RuntimeError):
    """Raised when MediaPipe HandLandmarker initialization or model loading fails."""


@dataclass(frozen=True)
class LandmarkPoint:
    """Single 3D hand landmark in normalized image coordinates or world meters."""

    id: int
    x: float
    y: float
    z: float

    def to_pixel(self, frame_width: int, frame_height: int) -> Tuple[int, int]:
        """Convert normalized [0, 1] coordinates into clamped pixel (x, y)."""
        px = int(max(0, min(frame_width - 1, round(self.x * frame_width))))
        py = int(max(0, min(frame_height - 1, round(self.y * frame_height))))
        return px, py


@dataclass(frozen=True)
class DetectedHand:
    """Complete detection payload for one tracked hand."""

    hand_index: int
    handedness: str
    handedness_score: float
    landmarks: Tuple[LandmarkPoint, ...]
    world_landmarks: Tuple[LandmarkPoint, ...]
    bounding_box: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max) in pixels

    def get_landmark(self, landmark_id: int) -> LandmarkPoint:
        """Retrieve a landmark by its MediaPipe index (0..20)."""
        if not 0 <= landmark_id < len(self.landmarks):
            raise IndexError(f"Landmark ID {landmark_id} out of range 0..{len(self.landmarks) - 1}.")
        return self.landmarks[landmark_id]


@dataclass(frozen=True)
class HandDetectionResult:
    """Frame-level output from HandDetector."""

    hands: Tuple[DetectedHand, ...]
    inference_time_ms: float
    timestamp_ms: int
    frame_width: int
    frame_height: int

    @property
    def has_hands(self) -> bool:
        """Return True when at least one hand was detected."""
        return len(self.hands) > 0

    @property
    def hand_count(self) -> int:
        """Return the number of detected hands in this frame."""
        return len(self.hands)

    def select_primary_hand(
        self,
        preferred_handedness: str = "Right",
    ) -> Optional[DetectedHand]:
        """Pick the active control hand deterministically across 0, 1, or 2 hands."""
        if not self.hands:
            return None
        if len(self.hands) == 1 or preferred_handedness == "Any":
            return self.hands[0]

        for hand in self.hands:
            if hand.handedness.lower() == preferred_handedness.lower():
                return hand
        return max(self.hands, key=lambda h: h.handedness_score)


def ensure_hand_landmarker_model(
    model_path: Path,
    model_url: str = HAND_LANDMARKER_MODEL_URL,
    download_if_missing: bool = True,
) -> Path:
    """Verify the HandLandmarker .task bundle exists or download it safely."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    if not download_if_missing:
        raise HandDetectorError(
            f"MediaPipe model asset missing at '{model_path}'. "
            "Run with --download-model or place hand_landmarker.task in models/."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.tmp")
    logger.info("Downloading HandLandmarker model to %s ...", model_path)
    try:
        urllib.request.urlretrieve(model_url, tmp_path)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise HandDetectorError("Downloaded model file is empty.")
        tmp_path.replace(model_path)
        logger.info("Downloaded HandLandmarker model (%d bytes).", model_path.stat().st_size)
        return model_path
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise HandDetectorError(
            f"Failed to download HandLandmarker model from {model_url}: {exc}"
        ) from exc


def _compute_bounding_box(
    landmarks: Tuple[LandmarkPoint, ...],
    frame_width: int,
    frame_height: int,
    padding_px: int = 12,
) -> Tuple[int, int, int, int]:
    """Calculate a clamped pixel bounding box around a set of normalized landmarks."""
    xs = [lm.x * frame_width for lm in landmarks]
    ys = [lm.y * frame_height for lm in landmarks]
    x_min = max(0, int(min(xs)) - padding_px)
    y_min = max(0, int(min(ys)) - padding_px)
    x_max = min(frame_width - 1, int(max(xs)) + padding_px)
    y_max = min(frame_height - 1, int(max(ys)) + padding_px)
    return x_min, y_min, x_max, y_max


class HandDetector:
    """Wrapper around MediaPipe Tasks HandLandmarker for VIDEO and IMAGE inference."""

    def __init__(
        self,
        config: Optional[HandTrackingConfig] = None,
        running_mode: str = "VIDEO",
        auto_download_model: bool = True,
    ) -> None:
        self._config = config or HandTrackingConfig()
        self._config.validate()

        mode_upper = running_mode.upper()
        if mode_upper not in {"VIDEO", "IMAGE"}:
            raise ValueError("running_mode must be 'VIDEO' or 'IMAGE'.")
        self._running_mode_name = mode_upper
        self._running_mode = (
            vision.RunningMode.VIDEO if mode_upper == "VIDEO" else vision.RunningMode.IMAGE
        )

        self._lock = threading.RLock()
        self._last_timestamp_ms: int = 0
        self._landmarker = self._create_landmarker(auto_download_model)

    def _create_landmarker(self, auto_download_model: bool) -> vision.HandLandmarker:
        """Instantiate MediaPipe HandLandmarker with validated configuration."""
        model_path = ensure_hand_landmarker_model(
            Path(self._config.model_path),
            download_if_missing=auto_download_model,
        )
        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=self._running_mode,
                num_hands=self._config.max_num_hands,
                min_hand_detection_confidence=self._config.min_hand_detection_confidence,
                min_hand_presence_confidence=self._config.min_hand_presence_confidence,
                min_tracking_confidence=self._config.min_tracking_confidence,
            )
            landmarker = vision.HandLandmarker.create_from_options(options)
            logger.info(
                "HandDetector initialized (mode=%s, max_hands=%d, det_conf=%.2f)",
                self._running_mode_name,
                self._config.max_num_hands,
                self._config.min_hand_detection_confidence,
            )
            return landmarker
        except Exception as exc:
            raise HandDetectorError(f"Failed to initialize MediaPipe HandLandmarker: {exc}") from exc

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> HandDetectionResult:
        """Detect hands and 21 landmarks from a BGR OpenCV frame."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            raise ValueError("Input frame must be a non-empty NumPy BGR image.")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Input frame must have shape (height, width, 3).")

        frame_height, frame_width = frame_bgr.shape[:2]
        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        start = time.perf_counter()
        with self._lock:
            if self._landmarker is None:
                raise HandDetectorError("HandDetector has been closed.")

            if self._running_mode == vision.RunningMode.VIDEO:
                raw_ts = (
                    int(timestamp_ms)
                    if timestamp_ms is not None
                    else int(time.perf_counter() * 1000)
                )
                # MediaPipe VIDEO mode requires strictly increasing timestamps
                safe_ts = max(raw_ts, self._last_timestamp_ms + 1)
                self._last_timestamp_ms = safe_ts
                raw_result = self._landmarker.detect_for_video(mp_image, safe_ts)
            else:
                safe_ts = int(timestamp_ms or 0)
                raw_result = self._landmarker.detect(mp_image)

        inference_ms = (time.perf_counter() - start) * 1000.0
        hands = self._parse_result(raw_result, frame_width, frame_height)

        return HandDetectionResult(
            hands=hands,
            inference_time_ms=inference_ms,
            timestamp_ms=safe_ts,
            frame_width=frame_width,
            frame_height=frame_height,
        )

    @staticmethod
    def _parse_result(
        raw_result: vision.HandLandmarkerResult,
        frame_width: int,
        frame_height: int,
    ) -> Tuple[DetectedHand, ...]:
        """Convert MediaPipe HandLandmarkerResult into immutable DetectedHand payloads."""
        if not raw_result or not raw_result.hand_landmarks:
            return ()

        detected: list[DetectedHand] = []
        for idx, lm_list in enumerate(raw_result.hand_landmarks):
            norm_points = tuple(
                LandmarkPoint(
                    id=lm_idx,
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                )
                for lm_idx, lm in enumerate(lm_list)
            )

            world_points: Tuple[LandmarkPoint, ...] = ()
            if raw_result.hand_world_landmarks and idx < len(raw_result.hand_world_landmarks):
                world_points = tuple(
                    LandmarkPoint(
                        id=lm_idx,
                        x=float(lm.x),
                        y=float(lm.y),
                        z=float(lm.z),
                    )
                    for lm_idx, lm in enumerate(raw_result.hand_world_landmarks[idx])
                )

            handedness_label = "Unknown"
            handedness_score = 0.0
            if raw_result.handedness and idx < len(raw_result.handedness) and raw_result.handedness[idx]:
                top_category = raw_result.handedness[idx][0]
                handedness_label = str(top_category.category_name or "Unknown")
                handedness_score = float(top_category.score or 0.0)

            bbox = _compute_bounding_box(norm_points, frame_width, frame_height)
            detected.append(
                DetectedHand(
                    hand_index=idx,
                    handedness=handedness_label,
                    handedness_score=handedness_score,
                    landmarks=norm_points,
                    world_landmarks=world_points,
                    bounding_box=bbox,
                )
            )

        return tuple(detected)

    @staticmethod
    def draw_basic_detection(
        frame_bgr: np.ndarray,
        result: HandDetectionResult,
    ) -> np.ndarray:
        """Draw bounding boxes, handedness labels, and landmark dots on a frame copy."""
        annotated = frame_bgr.copy()
        for hand in result.hands:
            x1, y1, x2, y2 = hand.bounding_box
            color = (0, 212, 255) if hand.handedness.lower() == "right" else (80, 220, 140)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f"{hand.handedness} ({hand.handedness_score:.2f})"
            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

            for lm in hand.landmarks:
                px, py = lm.to_pixel(result.frame_width, result.frame_height)
                radius = 5 if lm.id in (4, 8, 12, 16, 20) else 3
                cv2.circle(annotated, (px, py), radius, (255, 255, 255), -1)
        return annotated

    def close(self) -> None:
        """Release underlying MediaPipe HandLandmarker resources."""
        with self._lock:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None
                logger.info("HandDetector closed.")

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
