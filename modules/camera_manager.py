"""Threaded webcam capture manager with reconnect recovery and latency optimization."""

from __future__ import annotations

import logging
import platform
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np

from config import CameraConfig
from utils.helpers import FrameTimer

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or configured."""


@dataclass(frozen=True)
class FramePacket:
    """Immutable container for a captured webcam frame and its metadata."""

    frame: np.ndarray
    timestamp_ms: int
    sequence_id: int
    capture_fps: float
    width: int
    height: int


@dataclass(frozen=True)
class CameraStatus:
    """Live diagnostic status of the webcam stream."""

    connected: bool
    camera_index: int
    resolution: Tuple[int, int]
    actual_fps: float
    dropped_frames: int
    last_error: Optional[str] = None


def _open_video_capture(
    camera_index: int,
    capture_factory: Optional[Callable[..., Any]] = None,
) -> Any:
    """Open a VideoCapture device using platform-optimal backend with fallback."""
    if capture_factory is not None:
        return capture_factory(camera_index)

    if platform.system() == "Windows":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
            cap.release()
    return cv2.VideoCapture(camera_index)


def list_available_cameras(max_index: int = 5) -> List[int]:
    """Probe camera indices [0, max_index) and return indices that open cleanly."""
    available: List[int] = []
    for idx in range(max(1, max_index)):
        cap = None
        try:
            cap = _open_video_capture(idx)
            if cap is not None and cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    available.append(idx)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Camera probe failed at index %d: %s", idx, exc)
        finally:
            if cap is not None:
                cap.release()
    return available


class CameraManager:
    """Non-blocking background webcam capture manager."""

    def __init__(
        self,
        config: Optional[CameraConfig] = None,
        capture_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._config = (config or CameraConfig())
        self._config.validate()
        self._capture_factory = capture_factory

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture: Any = None

        self._timer = FrameTimer(window_size=30)
        self._latest_packet: Optional[FramePacket] = None
        self._sequence_id: int = 0
        self._dropped_frames: int = 0
        self._connected: bool = False
        self._actual_resolution: Tuple[int, int] = (
            self._config.frame_width,
            self._config.frame_height,
        )
        self._last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        """Return True while the capture worker thread is active."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def status(self) -> CameraStatus:
        """Return a thread-safe snapshot of current camera health."""
        with self._lock:
            return CameraStatus(
                connected=self._connected,
                camera_index=self._config.camera_index,
                resolution=self._actual_resolution,
                actual_fps=round(self._timer.fps, 2),
                dropped_frames=self._dropped_frames,
                last_error=self._last_error,
            )

    def start(self) -> None:
        """Open the configured webcam and start the background capture thread."""
        with self._lock:
            if self.is_running:
                return
            self._stop_event.clear()
            self._timer.reset()
            self._last_error = None
            self._capture = self._initialize_capture()
            self._connected = True

            self._thread = threading.Thread(
                target=self._capture_loop,
                name="CameraCaptureThread",
                daemon=True,
            )
            self._thread.start()
            logger.info(
                "CameraManager started on index=%d (%dx%d @ %d FPS)",
                self._config.camera_index,
                self._actual_resolution[0],
                self._actual_resolution[1],
                self._config.target_fps,
            )

    def stop(self) -> None:
        """Stop the capture thread and release the webcam handle."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            self._thread = None
            self._release_capture()
            self._connected = False
        logger.info("CameraManager stopped.")

    def update_config(self, config: CameraConfig) -> None:
        """Apply new camera settings, restarting capture if active."""
        config.validate()
        was_running = self.is_running
        if was_running:
            self.stop()
        with self._lock:
            self._config = config
            self._latest_packet = None
        if was_running:
            self.start()

    def read_latest_frame(self, copy: bool = True) -> Optional[FramePacket]:
        """Return the most recently captured FramePacket, or None if unavailable."""
        with self._lock:
            if self._latest_packet is None:
                return None
            if not copy:
                return self._latest_packet
            return FramePacket(
                frame=self._latest_packet.frame.copy(),
                timestamp_ms=self._latest_packet.timestamp_ms,
                sequence_id=self._latest_packet.sequence_id,
                capture_fps=self._latest_packet.capture_fps,
                width=self._latest_packet.width,
                height=self._latest_packet.height,
            )

    def _initialize_capture(self) -> Any:
        """Open and configure the OpenCV VideoCapture instance."""
        idx = self._config.camera_index
        cap = _open_video_capture(idx, self._capture_factory)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            msg = (
                f"Unable to open webcam at index {idx}. "
                "Verify camera connection and OS privacy permissions."
            )
            self._last_error = msg
            self._connected = False
            raise CameraError(msg)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.frame_height)
        cap.set(cv2.CAP_PROP_FPS, self._config.target_fps)
        # Keep capture queue minimal to reduce end-to-end cursor latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self._config.frame_width)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self._config.frame_height)
        self._actual_resolution = (actual_w, actual_h)
        return cap

    def _release_capture(self) -> None:
        """Release the underlying OpenCV capture object safely."""
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error releasing camera handle: %s", exc)
            finally:
                self._capture = None

    def _attempt_reconnect(self) -> bool:
        """Attempt to re-open a dropped camera connection."""
        with self._lock:
            self._release_capture()
            self._connected = False
            try:
                self._capture = self._initialize_capture()
                self._connected = True
                self._last_error = None
                logger.info("Webcam reconnected at index=%d.", self._config.camera_index)
                return True
            except CameraError as exc:
                self._last_error = str(exc)
                return False

    def _capture_loop(self) -> None:
        """Continuously grab frames on the worker thread until stopped."""
        consecutive_failures = 0
        max_failures_before_reconnect = 15

        while not self._stop_event.is_set():
            cap = self._capture
            if cap is None or not cap.isOpened():
                if not self._attempt_reconnect():
                    self._stop_event.wait(0.25)
                    continue
                cap = self._capture

            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                consecutive_failures += 1
                with self._lock:
                    self._dropped_frames += 1
                    self._last_error = "Temporary frame read failure."
                if consecutive_failures >= max_failures_before_reconnect:
                    logger.warning(
                        "Camera index=%d failed %d reads; attempting reconnect.",
                        self._config.camera_index,
                        consecutive_failures,
                    )
                    consecutive_failures = 0
                    self._attempt_reconnect()
                else:
                    time.sleep(0.005)
                continue

            consecutive_failures = 0
            if self._config.flip_horizontal:
                frame = cv2.flip(frame, 1)

            self._timer.tick()
            height, width = frame.shape[:2]
            timestamp_ms = int(time.perf_counter() * 1000)

            with self._lock:
                self._sequence_id += 1
                self._connected = True
                self._last_error = None
                self._actual_resolution = (width, height)
                self._latest_packet = FramePacket(
                    frame=frame,
                    timestamp_ms=timestamp_ms,
                    sequence_id=self._sequence_id,
                    capture_fps=self._timer.fps,
                    width=width,
                    height=height,
                )

    def __enter__(self) -> "CameraManager":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
