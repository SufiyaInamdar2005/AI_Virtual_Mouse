"""Core utility helpers for logging, timing, thread-safe state, and diagnostics."""

from __future__ import annotations

import importlib
import logging
import platform
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional, Tuple, TypeVar

from config import DEFAULT_LOG_PATH, HAND_LANDMARKER_MODEL_PATH, ensure_project_directories

T = TypeVar("T")


def setup_logging(
    log_path: Path = DEFAULT_LOG_PATH,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure root logging with rotating file and console handlers."""
    ensure_project_directories()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Avoid duplicating handlers if setup_logging is invoked multiple times
    if not root_logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler = RotatingFileHandler(
            filename=str(log_path),
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)

        root_logger.addHandler(file_handler)
        root_logger.addHandler(console_handler)

    return logging.getLogger("ai_virtual_mouse")


class FrameTimer:
    """High-precision rolling FPS and frame-latency tracker."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        self._frame_times: Deque[float] = deque(maxlen=window_size)
        self._latencies_ms: Deque[float] = deque(maxlen=window_size)
        self._last_tick: Optional[float] = None

    def tick(self, processing_latency_ms: Optional[float] = None) -> float:
        """Record a frame boundary and return the instantaneous delta in seconds."""
        now = time.perf_counter()
        delta = 0.0
        if self._last_tick is not None:
            delta = max(1e-6, now - self._last_tick)
            self._frame_times.append(delta)
        self._last_tick = now

        if processing_latency_ms is not None and processing_latency_ms >= 0.0:
            self._latencies_ms.append(float(processing_latency_ms))
        return delta

    @property
    def fps(self) -> float:
        """Return rolling average frames per second."""
        if not self._frame_times:
            return 0.0
        avg_delta = sum(self._frame_times) / len(self._frame_times)
        return 1.0 / avg_delta if avg_delta > 0 else 0.0

    @property
    def avg_latency_ms(self) -> float:
        """Return rolling average processing latency in milliseconds."""
        if not self._latencies_ms:
            return 0.0
        return sum(self._latencies_ms) / len(self._latencies_ms)

    def reset(self) -> None:
        """Clear recorded timing samples."""
        self._frame_times.clear()
        self._latencies_ms.clear()
        self._last_tick = None


class ThreadSafeState:
    """Thread-safe key-value state store shared across camera, CV, and UI threads."""

    def __init__(self, initial_values: Optional[Dict[str, Any]] = None) -> None:
        self._lock = threading.RLock()
        self._state: Dict[str, Any] = dict(initial_values or {})

    def set(self, key: str, value: Any) -> None:
        """Store a single state key atomically."""
        with self._lock:
            self._state[key] = value

    def update(self, **kwargs: Any) -> None:
        """Update multiple state keys atomically."""
        with self._lock:
            self._state.update(kwargs)

    def get(self, key: str, default: Any = None) -> Any:
        """Read a single state key safely."""
        with self._lock:
            return self._state.get(key, default)

    def snapshot(self) -> Dict[str, Any]:
        """Return a shallow copy of the entire state dictionary."""
        with self._lock:
            return dict(self._state)


def safe_execute(
    func: Callable[..., T],
    *args: Any,
    default: Optional[T] = None,
    error_label: str = "operation",
    **kwargs: Any,
) -> Optional[T]:
    """Execute a callable while logging unexpected exceptions without crashing."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("ai_virtual_mouse").exception(
            "Unhandled error during %s: %s", error_label, exc
        )
        return default


@dataclass
class EnvironmentStatus:
    """Structured report of Python runtime, dependencies, screen, and model assets."""

    python_version: str
    platform_info: str
    dependencies: Dict[str, Tuple[bool, str]] = field(default_factory=dict)
    mediapipe_tasks_available: bool = False
    hand_landmarker_model_present: bool = False
    screen_resolution: Optional[Tuple[int, int]] = None

    @property
    def all_dependencies_ready(self) -> bool:
        """Return True when all required libraries and MediaPipe Tasks API are importable."""
        return (
            all(ok for ok, _ in self.dependencies.values())
            and self.mediapipe_tasks_available
        )


def check_environment(
    model_path: Path = HAND_LANDMARKER_MODEL_PATH,
) -> EnvironmentStatus:
    """Inspect runtime dependencies, MediaPipe Tasks support, screen size, and model file."""
    required_modules = [
        ("cv2", "opencv-python"),
        ("mediapipe", "mediapipe"),
        ("pyautogui", "pyautogui"),
        ("numpy", "numpy"),
        ("customtkinter", "customtkinter"),
        ("matplotlib", "matplotlib"),
        ("PIL", "pillow"),
        ("pynput", "pynput"),
    ]

    deps: Dict[str, Tuple[bool, str]] = {}
    for import_name, package_label in required_modules:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "installed")
            deps[package_label] = (True, str(version))
        except Exception as exc:  # noqa: BLE001
            deps[package_label] = (False, f"missing ({exc})")

    mp_tasks_ok = False
    try:
        vision_mod = importlib.import_module("mediapipe.tasks.python.vision")
        mp_tasks_ok = all(
            hasattr(vision_mod, attr)
            for attr in (
                "HandLandmarker",
                "HandLandmarkerOptions",
                "HandLandmarksConnections",
                "RunningMode",
            )
        )
    except Exception:  # noqa: BLE001
        mp_tasks_ok = False

    screen_res: Optional[Tuple[int, int]] = None
    try:
        pyautogui_mod = importlib.import_module("pyautogui")
        size = pyautogui_mod.size()
        screen_res = (int(size.width), int(size.height))
    except Exception:  # noqa: BLE001
        screen_res = None

    return EnvironmentStatus(
        python_version=platform.python_version(),
        platform_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
        dependencies=deps,
        mediapipe_tasks_available=mp_tasks_ok,
        hand_landmarker_model_present=model_path.exists(),
        screen_resolution=screen_res,
    )
