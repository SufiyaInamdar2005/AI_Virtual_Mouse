"""2D cursor smoothing filters: One Euro Filter, Exponential, and Moving Average."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from typing import Deque, Optional, Tuple

from config import CursorConfig


class BaseFilter2D(ABC):
    """Abstract interface for 2D signal smoothing filters."""

    @abstractmethod
    def filter(self, x: float, y: float, timestamp_sec: Optional[float] = None) -> Tuple[float, float]:
        """Filter raw (x, y) coordinates and return smoothed (x, y)."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal filter state."""


class _LowPassFilter1D:
    """First-order exponential low-pass filter used by OneEuroFilter2D."""

    def __init__(self) -> None:
        self._initialized = False
        self._hat_x: float = 0.0

    def filter(self, value: float, alpha: float) -> float:
        if not self._initialized:
            self._initialized = True
            self._hat_x = float(value)
            return self._hat_x
        self._hat_x = alpha * float(value) + (1.0 - alpha) * self._hat_x
        return self._hat_x

    def last_value(self) -> float:
        return self._hat_x

    def reset(self) -> None:
        self._initialized = False
        self._hat_x = 0.0


def _smoothing_alpha(cutoff: float, dt: float) -> float:
    """Compute discrete-time low-pass smoothing factor alpha from cutoff frequency (Hz)."""
    tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
    return 1.0 / (1.0 + tau / max(1e-5, dt))


class OneEuroFilter2D(BaseFilter2D):
    """Adaptive 2D One Euro Filter minimizing jitter at rest and lag during fast motion."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self._min_cutoff = max(0.05, float(min_cutoff))
        self._beta = max(0.0, float(beta))
        self._d_cutoff = max(0.05, float(d_cutoff))

        self._x_filter = _LowPassFilter1D()
        self._y_filter = _LowPassFilter1D()
        self._dx_filter = _LowPassFilter1D()
        self._dy_filter = _LowPassFilter1D()
        self._last_timestamp: Optional[float] = None

    def filter(
        self,
        x: float,
        y: float,
        timestamp_sec: Optional[float] = None,
    ) -> Tuple[float, float]:
        if self._last_timestamp is None:
            self._last_timestamp = timestamp_sec if timestamp_sec is not None else 0.0
            sx = self._x_filter.filter(x, 1.0)
            sy = self._y_filter.filter(y, 1.0)
            self._dx_filter.filter(0.0, 1.0)
            self._dy_filter.filter(0.0, 1.0)
            return sx, sy

        if timestamp_sec is not None:
            dt = max(1e-4, float(timestamp_sec) - self._last_timestamp)
            self._last_timestamp = float(timestamp_sec)
        else:
            dt = 1.0 / 30.0
            self._last_timestamp += dt

        dx = (float(x) - self._x_filter.last_value()) / dt
        dy = (float(y) - self._y_filter.last_value()) / dt

        alpha_d = _smoothing_alpha(self._d_cutoff, dt)
        edx = self._dx_filter.filter(dx, alpha_d)
        edy = self._dy_filter.filter(dy, alpha_d)

        speed = math.hypot(edx, edy)
        cutoff = self._min_cutoff + self._beta * speed
        alpha = _smoothing_alpha(cutoff, dt)

        return self._x_filter.filter(x, alpha), self._y_filter.filter(y, alpha)

    def reset(self) -> None:
        self._x_filter.reset()
        self._y_filter.reset()
        self._dx_filter.reset()
        self._dy_filter.reset()
        self._last_timestamp = None


class ExponentialSmoother2D(BaseFilter2D):
    """Fixed-alpha exponential moving average filter."""

    def __init__(self, alpha: float = 0.35) -> None:
        self._alpha = max(0.01, min(1.0, float(alpha)))
        self._last_x: Optional[float] = None
        self._last_y: Optional[float] = None

    def filter(
        self,
        x: float,
        y: float,
        timestamp_sec: Optional[float] = None,
    ) -> Tuple[float, float]:
        if self._last_x is None or self._last_y is None:
            self._last_x = float(x)
            self._last_y = float(y)
            return self._last_x, self._last_y

        self._last_x = self._alpha * float(x) + (1.0 - self._alpha) * self._last_x
        self._last_y = self._alpha * float(y) + (1.0 - self._alpha) * self._last_y
        return self._last_x, self._last_y

    def reset(self) -> None:
        self._last_x = None
        self._last_y = None


class MovingAverageFilter2D(BaseFilter2D):
    """Sliding-window arithmetic mean filter."""

    def __init__(self, window_size: int = 5) -> None:
        self._window_size = max(1, int(window_size))
        self._xs: Deque[float] = deque(maxlen=self._window_size)
        self._ys: Deque[float] = deque(maxlen=self._window_size)

    def filter(
        self,
        x: float,
        y: float,
        timestamp_sec: Optional[float] = None,
    ) -> Tuple[float, float]:
        self._xs.append(float(x))
        self._ys.append(float(y))
        return sum(self._xs) / len(self._xs), sum(self._ys) / len(self._ys)

    def reset(self) -> None:
        self._xs.clear()
        self._ys.clear()


def create_filter_from_config(cursor_config: CursorConfig) -> BaseFilter2D:
    """Instantiate the configured 2D smoothing filter."""
    cursor_config.validate()
    mode = cursor_config.smoothing_mode
    if mode == "exponential":
        return ExponentialSmoother2D(alpha=cursor_config.smoothing_factor)
    if mode == "moving_average":
        return MovingAverageFilter2D(window_size=cursor_config.moving_average_window)
    return OneEuroFilter2D(
        min_cutoff=cursor_config.one_euro_min_cutoff,
        beta=cursor_config.one_euro_beta,
        d_cutoff=cursor_config.one_euro_d_cutoff,
    )
