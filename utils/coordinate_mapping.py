"""Coordinate mapping between normalized webcam ROI and desktop screen space."""

from __future__ import annotations

import ctypes
import platform
from dataclasses import dataclass
from typing import Sequence, Tuple

from config import CursorConfig


def lerp(start: float, end: float, t: float) -> float:
    """Linearly interpolate between start and end by factor t in [0, 1]."""
    t_clamped = max(0.0, min(1.0, float(t)))
    return float(start + (end - start) * t_clamped)


@dataclass(frozen=True)
class ScreenBounds:
    """Desktop target screen bounds (supports primary or virtual multi-monitor)."""

    origin_x: int = 0
    origin_y: int = 0
    width: int = 1920
    height: int = 1080

    @property
    def max_x(self) -> int:
        return self.origin_x + max(1, self.width) - 1

    @property
    def max_y(self) -> int:
        return self.origin_y + max(1, self.height) - 1


def detect_primary_screen_bounds() -> ScreenBounds:
    """Query primary screen dimensions via PyAutoGUI with safe fallback."""
    try:
        import pyautogui

        size = pyautogui.size()
        return ScreenBounds(origin_x=0, origin_y=0, width=int(size.width), height=int(size.height))
    except Exception:  # noqa: BLE001
        return ScreenBounds(origin_x=0, origin_y=0, width=1920, height=1080)


def detect_screen_bounds(multi_monitor: bool = False) -> ScreenBounds:
    """Detect primary screen or virtual multi-monitor desktop bounds."""
    if multi_monitor and platform.system() == "Windows":
        try:
            user32 = ctypes.windll.user32
            origin_x = int(user32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
            origin_y = int(user32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
            width = int(user32.GetSystemMetrics(78))     # SM_CXVIRTUALSCREEN
            height = int(user32.GetSystemMetrics(79))    # SM_CYVIRTUALSCREEN
            if width > 0 and height > 0:
                return ScreenBounds(origin_x=origin_x, origin_y=origin_y, width=width, height=height)
        except Exception:  # noqa: BLE001
            pass
    return detect_primary_screen_bounds()


def calibrate_roi_margins(
    samples_xy: Sequence[Tuple[float, float]],
    padding: float = 0.03,
) -> Tuple[float, float, float, float]:
    """Compute validated (left, right, top, bottom) ROI margins from calibration samples."""
    if len(samples_xy) < 2:
        raise ValueError("At least two calibration corner samples are required.")
    xs = [max(0.0, min(1.0, float(x))) for x, _ in samples_xy]
    ys = [max(0.0, min(1.0, float(y))) for _, y in samples_xy]

    left = max(0.02, min(0.35, min(xs) - padding))
    right = max(0.02, min(0.35, 1.0 - (max(xs) + padding)))
    top = max(0.02, min(0.35, min(ys) - padding))
    bottom = max(0.02, min(0.40, 1.0 - (max(ys) + padding)))
    return round(left, 3), round(right, 3), round(top, 3), round(bottom, 3)


class CoordinateMapper:
    """Maps normalized webcam fingertip coordinates inside an active ROI to screen pixels."""

    def __init__(
        self,
        cursor_config: CursorConfig | None = None,
        screen_bounds: ScreenBounds | None = None,
        edge_padding_px: int = 2,
    ) -> None:
        self._config = cursor_config or CursorConfig()
        self._config.validate()
        self._screen = screen_bounds or detect_screen_bounds(
            multi_monitor=self._config.multi_monitor
        )
        self._edge_padding_px = max(0, int(edge_padding_px))

    @property
    def screen_bounds(self) -> ScreenBounds:
        """Return active screen bounds."""
        return self._screen

    def update_config(
        self,
        cursor_config: CursorConfig,
        screen_bounds: ScreenBounds | None = None,
    ) -> None:
        """Update ROI margins, sensitivity, or screen bounds dynamically."""
        cursor_config.validate()
        self._config = cursor_config
        if screen_bounds is not None:
            self._screen = screen_bounds

    def normalized_roi(self) -> Tuple[float, float, float, float]:
        """Return active webcam control region as (x_min, y_min, x_max, y_max) in [0, 1]."""
        x_min = self._config.roi_margin_left
        x_max = max(x_min + 0.10, 1.0 - self._config.roi_margin_right)
        y_min = self._config.roi_margin_top
        y_max = max(y_min + 0.10, 1.0 - self._config.roi_margin_bottom)
        return x_min, y_min, min(1.0, x_max), min(1.0, y_max)

    def roi_pixel_rect(self, frame_width: int, frame_height: int) -> Tuple[int, int, int, int]:
        """Return active ROI rectangle in webcam frame pixel coordinates."""
        x_min, y_min, x_max, y_max = self.normalized_roi()
        return (
            int(round(x_min * frame_width)),
            int(round(y_min * frame_height)),
            int(round(x_max * frame_width)),
            int(round(y_max * frame_height)),
        )

    def map_to_screen(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        """Map normalized fingertip coordinates (norm_x, norm_y) to clamped screen (x, y)."""
        x_min, y_min, x_max, y_max = self.normalized_roi()
        roi_w = max(1e-4, x_max - x_min)
        roi_h = max(1e-4, y_max - y_min)

        # Normalize inside ROI to [0, 1]
        u = (float(norm_x) - x_min) / roi_w
        v = (float(norm_y) - y_min) / roi_h

        # Apply sensitivity scaling around ROI center (0.5, 0.5)
        sens = self._config.sensitivity
        u_scaled = 0.5 + (u - 0.5) * sens
        v_scaled = 0.5 + (v - 0.5) * sens

        u_clamped = max(0.0, min(1.0, u_scaled))
        v_clamped = max(0.0, min(1.0, v_scaled))

        min_sx = float(self._screen.origin_x + self._edge_padding_px)
        max_sx = float(max(min_sx, self._screen.max_x - self._edge_padding_px))
        min_sy = float(self._screen.origin_y + self._edge_padding_px)
        max_sy = float(max(min_sy, self._screen.max_y - self._edge_padding_px))

        screen_x = lerp(min_sx, max_sx, u_clamped)
        screen_y = lerp(min_sy, max_sy, v_clamped)
        return screen_x, screen_y
