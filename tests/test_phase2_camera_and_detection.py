"""Phase 2 tests for webcam capture management and MediaPipe HandDetector."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Tuple

import cv2
import numpy as np
import pytest

import main as app_main
from config import HAND_LANDMARKER_MODEL_PATH, CameraConfig, HandTrackingConfig
from modules.camera_manager import CameraError, CameraManager
from modules.hand_detector import (
    DetectedHand,
    HandDetectionResult,
    HandDetector,
    HandDetectorError,
    LandmarkPoint,
    ensure_hand_landmarker_model,
)


class _FakeVideoCapture:
    """Deterministic in-memory VideoCapture stub for testing CameraManager."""

    def __init__(
        self,
        opened: bool = True,
        width: int = 640,
        height: int = 480,
        fail_after: int | None = None,
    ) -> None:
        self._opened = opened
        self._width = width
        self._height = height
        self._fail_after = fail_after
        self._read_count = 0
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802 (matches OpenCV API)
        return self._opened and not self.released

    def set(self, prop_id: int, value: float) -> bool:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            self._width = int(value)
        elif prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            self._height = int(value)
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        return 30.0

    def read(self) -> Tuple[bool, np.ndarray | None]:
        self._read_count += 1
        if self._fail_after is not None and self._read_count > self._fail_after:
            return False, None
        frame = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        # Paint asymmetric marker on left edge so horizontal flip is observable
        frame[:, :20] = (255, 100, 50)
        return True, frame

    def release(self) -> None:
        self.released = True


def test_camera_manager_captures_and_flips_frames() -> None:
    """CameraManager should read frames asynchronously, flip horizontally, and stop cleanly."""
    cfg = CameraConfig(camera_index=0, frame_width=320, frame_height=240, flip_horizontal=True)
    fake_cap = _FakeVideoCapture(opened=True, width=320, height=240)

    with CameraManager(cfg, capture_factory=lambda _idx: fake_cap) as manager:
        packet = None
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            packet = manager.read_latest_frame()
            if packet is not None and packet.sequence_id >= 2:
                break
            time.sleep(0.01)

        assert packet is not None
        assert packet.width == 320 and packet.height == 240
        # Marker painted on left edge moves to right edge when flip_horizontal=True
        assert tuple(packet.frame[0, -1]) == (255, 100, 50)
        assert manager.status.connected is True

    assert fake_cap.released is True
    assert manager.is_running is False


def test_camera_manager_raises_on_unavailable_camera() -> None:
    """CameraManager should raise CameraError when VideoCapture fails to open."""
    cfg = CameraConfig(camera_index=99)
    manager = CameraManager(cfg, capture_factory=lambda _idx: _FakeVideoCapture(opened=False))

    with pytest.raises(CameraError):
        manager.start()

    assert manager.status.connected is False
    assert manager.status.last_error is not None


def test_camera_manager_recovers_after_temporary_read_failures() -> None:
    """CameraManager should track dropped frames and reconnect on repeated failures."""
    attempts: list[_FakeVideoCapture] = []

    def factory(_idx: int) -> Any:
        if not attempts:
            cap = _FakeVideoCapture(opened=True, width=320, height=240, fail_after=2)
        else:
            cap = _FakeVideoCapture(opened=True, width=320, height=240, fail_after=None)
        attempts.append(cap)
        return cap

    cfg = CameraConfig(camera_index=0, frame_width=320, frame_height=240, flip_horizontal=False)
    with CameraManager(cfg, capture_factory=factory) as manager:
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline:
            if len(attempts) >= 2 and manager.status.connected:
                break
            time.sleep(0.02)

        assert len(attempts) >= 2
        assert manager.status.dropped_frames > 0
        assert manager.status.connected is True


def test_ensure_model_missing_without_download_raises(tmp_path: Path) -> None:
    """Missing model with download_if_missing=False should raise HandDetectorError."""
    missing = tmp_path / "missing_hand_landmarker.task"
    with pytest.raises(HandDetectorError):
        ensure_hand_landmarker_model(missing, download_if_missing=False)


def test_hand_detector_video_and_image_modes() -> None:
    """Real HandLandmarker should initialize and process frames cleanly in VIDEO and IMAGE modes."""
    assert HAND_LANDMARKER_MODEL_PATH.exists(), "hand_landmarker.task must exist for Phase 2 tests."
    cfg = HandTrackingConfig(model_path=str(HAND_LANDMARKER_MODEL_PATH), max_num_hands=2)

    blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)

    with HandDetector(cfg, running_mode="VIDEO", auto_download_model=False) as video_det:
        # Duplicate timestamp_ms values must be safely made strictly monotonic
        res1 = video_det.detect(blank_frame, timestamp_ms=100)
        res2 = video_det.detect(blank_frame, timestamp_ms=100)
        assert res1.hand_count == 0
        assert res2.timestamp_ms > res1.timestamp_ms
        assert res1.inference_time_ms >= 0.0

        annotated = video_det.draw_basic_detection(blank_frame, res1)
        assert annotated.shape == blank_frame.shape

    with HandDetector(cfg, running_mode="IMAGE", auto_download_model=False) as image_det:
        res_img = image_det.detect(blank_frame)
        assert res_img.has_hands is False


def test_hand_detector_rejects_invalid_frames() -> None:
    """HandDetector should validate frame dimensions and non-empty images."""
    cfg = HandTrackingConfig(model_path=str(HAND_LANDMARKER_MODEL_PATH))
    with HandDetector(cfg, running_mode="IMAGE", auto_download_model=False) as detector:
        with pytest.raises(ValueError):
            detector.detect(np.empty((0, 0, 3), dtype=np.uint8))
        with pytest.raises(ValueError):
            detector.detect(np.zeros((100, 100), dtype=np.uint8))


def test_select_primary_hand_logic() -> None:
    """select_primary_hand should prefer configured handedness across multi-hand results."""
    dummy_lms = tuple(LandmarkPoint(i, 0.5, 0.5, 0.0) for i in range(21))
    left_hand = DetectedHand(0, "Left", 0.92, dummy_lms, (), (10, 10, 100, 100))
    right_hand = DetectedHand(1, "Right", 0.85, dummy_lms, (), (120, 10, 220, 100))

    result = HandDetectionResult(
        hands=(left_hand, right_hand),
        inference_time_ms=5.0,
        timestamp_ms=1,
        frame_width=320,
        frame_height=240,
    )
    assert result.select_primary_hand("Right") == right_hand
    assert result.select_primary_hand("Left") == left_hand
    assert result.select_primary_hand("Any") == left_hand


def test_main_cli_check_env_with_model_present(tmp_path: Path) -> None:
    """Phase 1 CLI flags remain compatible after Phase 2 additions."""
    cfg_file = tmp_path / "phase2_cli.json"
    exit_code = app_main.main(["--check-env", "--config", str(cfg_file)])
    assert exit_code == 0
