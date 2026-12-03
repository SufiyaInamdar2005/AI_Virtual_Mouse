"""Virtual cursor controller integrating ROI mapping, smoothing, and safe OS dispatch."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
import pyautogui

from config import CursorConfig
from utils.coordinate_mapping import CoordinateMapper, ScreenBounds, detect_screen_bounds
from utils.smoothing import BaseFilter2D, create_filter_from_config

logger = logging.getLogger(__name__)


def _default_move_to(x: int, y: int) -> None:
    """Move the OS cursor immediately without PyAutoGUI's default 0.1s pause."""
    pyautogui.moveTo(x, y, _pause=False)


@dataclass(frozen=True)
class CursorUpdate:
    """Telemetry snapshot emitted by CursorController on each frame."""

    screen_x: int
    screen_y: int
    raw_screen_x: float
    raw_screen_y: float
    delta_px: float
    moved: bool
    paused: bool


class CursorController:
    """Smooth, jitter-free virtual cursor driver using index fingertip coordinates."""

    def __init__(
        self,
        cursor_config: Optional[CursorConfig] = None,
        screen_bounds: Optional[ScreenBounds] = None,
        move_fn: Optional[Callable[[int, int], None]] = None,
        enable_pyautogui_failsafe: bool = True,
    ) -> None:
        self._config = cursor_config or CursorConfig()
        self._config.validate()
        self._mapper = CoordinateMapper(self._config, screen_bounds=screen_bounds)
        self._filter: BaseFilter2D = create_filter_from_config(self._config)
        self._move_fn: Callable[[int, int], None] = move_fn or _default_move_to

        if move_fn is None:
            pyautogui.FAILSAFE = bool(enable_pyautogui_failsafe)
            pyautogui.PAUSE = 0.0

        self._last_output: Optional[Tuple[int, int]] = None

    @property
    def mapper(self) -> CoordinateMapper:
        """Expose underlying CoordinateMapper for ROI rendering and inspection."""
        return self._mapper

    @property
    def last_position(self) -> Optional[Tuple[int, int]]:
        """Return last computed screen (x, y) position, if any."""
        return self._last_output

    def update_config(
        self,
        cursor_config: CursorConfig,
        screen_bounds: Optional[ScreenBounds] = None,
    ) -> None:
        """Apply updated sensitivity, ROI, or smoothing mode cleanly."""
        cursor_config.validate()
        mode_changed = (
            cursor_config.smoothing_mode != self._config.smoothing_mode
            or cursor_config.smoothing_factor != self._config.smoothing_factor
            or cursor_config.moving_average_window != self._config.moving_average_window
            or cursor_config.one_euro_min_cutoff != self._config.one_euro_min_cutoff
            or cursor_config.one_euro_beta != self._config.one_euro_beta
            or cursor_config.one_euro_d_cutoff != self._config.one_euro_d_cutoff
        )
        self._config = cursor_config
        resolved_bounds = screen_bounds or detect_screen_bounds(
            multi_monitor=cursor_config.multi_monitor
        )
        self._mapper.update_config(cursor_config, screen_bounds=resolved_bounds)
        if mode_changed:
            self._filter = create_filter_from_config(cursor_config)
            self._last_output = None

    def reset(self) -> None:
        """Reset smoothing state (call on hand tracking loss or pause)."""
        self._filter.reset()
        self._last_output = None

    def compute_target(
        self,
        norm_x: float,
        norm_y: float,
        timestamp_sec: Optional[float] = None,
    ) -> CursorUpdate:
        """Map and smooth normalized fingertip coordinates without moving the OS cursor."""
        ts = timestamp_sec if timestamp_sec is not None else time.perf_counter()
        raw_sx, raw_sy = self._mapper.map_to_screen(norm_x, norm_y)
        smooth_x, smooth_y = self._filter.filter(raw_sx, raw_sy, timestamp_sec=ts)

        target_x = int(round(smooth_x))
        target_y = int(round(smooth_y))

        if self._last_output is None:
            delta_px = 0.0
            moved = True
        else:
            delta_px = math.hypot(
                target_x - self._last_output[0],
                target_y - self._last_output[1],
            )
            moved = delta_px >= self._config.dead_zone_px

        if moved:
            self._last_output = (target_x, target_y)
        else:
            target_x, target_y = self._last_output  # type: ignore[misc]

        return CursorUpdate(
            screen_x=target_x,
            screen_y=target_y,
            raw_screen_x=raw_sx,
            raw_screen_y=raw_sy,
            delta_px=round(delta_px, 2),
            moved=moved,
            paused=True,
        )

    def update_cursor(
        self,
        norm_x: float,
        norm_y: float,
        timestamp_sec: Optional[float] = None,
        active: bool = True,
        dispatch_os_move: bool = True,
    ) -> CursorUpdate:
        """Compute smoothed screen coordinates and optionally move the OS mouse."""
        if not active:
            return CursorUpdate(
                screen_x=self._last_output[0] if self._last_output else 0,
                screen_y=self._last_output[1] if self._last_output else 0,
                raw_screen_x=0.0,
                raw_screen_y=0.0,
                delta_px=0.0,
                moved=False,
                paused=True,
            )

        computed = self.compute_target(norm_x, norm_y, timestamp_sec=timestamp_sec)
        actually_moved = False
        if computed.moved and dispatch_os_move:
            try:
                self._move_fn(computed.screen_x, computed.screen_y)
                actually_moved = True
            except pyautogui.FailSafeException:
                logger.warning("PyAutoGUI fail-safe triggered during cursor move.")
                raise
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to move cursor to (%d, %d): %s", computed.screen_x, computed.screen_y, exc)
        elif computed.moved and not dispatch_os_move:
            actually_moved = True

        return CursorUpdate(
            screen_x=computed.screen_x,
            screen_y=computed.screen_y,
            raw_screen_x=computed.raw_screen_x,
            raw_screen_y=computed.raw_screen_y,
            delta_px=computed.delta_px,
            moved=actually_moved,
            paused=False,
        )

    def draw_control_roi(
        self,
        frame_bgr: np.ndarray,
        active_tip_norm: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        """Overlay the active cursor-mapping ROI box onto a BGR webcam frame."""
        height, width = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self._mapper.roi_pixel_rect(width, height)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 175, 255), 1, cv2.LINE_AA)
        cv2.putText(
            frame_bgr,
            "ACTIVE CONTROL ZONE",
            (x1 + 6, max(18, y1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 175, 255),
            1,
            cv2.LINE_AA,
        )
        if active_tip_norm is not None:
            px = int(max(0, min(width - 1, round(active_tip_norm[0] * width))))
            py = int(max(0, min(height - 1, round(active_tip_norm[1] * height))))
            cv2.circle(frame_bgr, (px, py), 10, (0, 212, 255), 2, cv2.LINE_AA)
        return frame_bgr
