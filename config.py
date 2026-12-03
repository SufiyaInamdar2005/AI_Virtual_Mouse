"""Centralized configuration management for the AI Virtual Mouse system.

Provides strongly typed configuration dataclasses, validation bounds,
default project paths, and JSON persistence so user preferences survive
across application sessions.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)

# Project directory layout
BASE_DIR: Path = Path(__file__).resolve().parent
MODULES_DIR: Path = BASE_DIR / "modules"
INTERFACE_DIR: Path = BASE_DIR / "interface"
UTILS_DIR: Path = BASE_DIR / "utils"
ASSETS_DIR: Path = BASE_DIR / "assets"
ICONS_DIR: Path = ASSETS_DIR / "icons"
MODELS_DIR: Path = BASE_DIR / "models"
TESTS_DIR: Path = BASE_DIR / "tests"
LOGS_DIR: Path = BASE_DIR / "logs"

DEFAULT_CONFIG_PATH: Path = BASE_DIR / "config.json"
DEFAULT_LOG_PATH: Path = LOGS_DIR / "ai_virtual_mouse.log"
HAND_LANDMARKER_MODEL_PATH: Path = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    """Clamp a numeric value into the inclusive [minimum, maximum] range."""
    return max(minimum, min(maximum, value))


@dataclass
class CameraConfig:
    """Webcam capture parameters."""

    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: int = 30
    flip_horizontal: bool = True

    def validate(self) -> None:
        """Ensure camera settings stay within valid bounds."""
        self.camera_index = max(0, int(self.camera_index))
        self.frame_width = int(_clamp(self.frame_width, 320, 3840))
        self.frame_height = int(_clamp(self.frame_height, 240, 2160))
        self.target_fps = int(_clamp(self.target_fps, 10, 120))
        self.flip_horizontal = bool(self.flip_horizontal)


@dataclass
class HandTrackingConfig:
    """MediaPipe HandLandmarker detection and tracking parameters."""

    model_path: str = str(HAND_LANDMARKER_MODEL_PATH)
    max_num_hands: int = 2
    min_hand_detection_confidence: float = 0.65
    min_hand_presence_confidence: float = 0.60
    min_tracking_confidence: float = 0.60
    preferred_handedness: str = "Right"  # "Right", "Left", or "Any"
    draw_landmarks: bool = True
    draw_connections: bool = True

    def validate(self) -> None:
        """Validate tracking confidence thresholds and hand preferences."""
        self.max_num_hands = int(_clamp(self.max_num_hands, 1, 2))
        self.min_hand_detection_confidence = float(
            _clamp(self.min_hand_detection_confidence, 0.1, 0.99)
        )
        self.min_hand_presence_confidence = float(
            _clamp(self.min_hand_presence_confidence, 0.1, 0.99)
        )
        self.min_tracking_confidence = float(
            _clamp(self.min_tracking_confidence, 0.1, 0.99)
        )
        if self.preferred_handedness not in {"Right", "Left", "Any"}:
            self.preferred_handedness = "Right"


@dataclass
class CursorConfig:
    """Cursor mapping, active ROI bounds, and smoothing filter parameters."""

    sensitivity: float = 1.35
    smoothing_mode: str = "one_euro"  # "one_euro", "exponential", "moving_average"
    smoothing_factor: float = 0.35
    moving_average_window: int = 5
    one_euro_min_cutoff: float = 1.2
    one_euro_beta: float = 0.04
    one_euro_d_cutoff: float = 1.0
    dead_zone_px: float = 2.5
    roi_margin_left: float = 0.12
    roi_margin_right: float = 0.12
    roi_margin_top: float = 0.12
    roi_margin_bottom: float = 0.22
    multi_monitor: bool = False

    def validate(self) -> None:
        """Clamp ROI margins, sensitivity, and filter parameters."""
        self.sensitivity = float(_clamp(self.sensitivity, 0.3, 4.0))
        if self.smoothing_mode not in {"one_euro", "exponential", "moving_average"}:
            self.smoothing_mode = "one_euro"
        self.smoothing_factor = float(_clamp(self.smoothing_factor, 0.05, 0.95))
        self.moving_average_window = int(_clamp(self.moving_average_window, 2, 20))
        self.one_euro_min_cutoff = float(_clamp(self.one_euro_min_cutoff, 0.1, 10.0))
        self.one_euro_beta = float(_clamp(self.one_euro_beta, 0.001, 1.0))
        self.one_euro_d_cutoff = float(_clamp(self.one_euro_d_cutoff, 0.1, 10.0))
        self.dead_zone_px = float(_clamp(self.dead_zone_px, 0.0, 20.0))
        self.roi_margin_left = float(_clamp(self.roi_margin_left, 0.02, 0.35))
        self.roi_margin_right = float(_clamp(self.roi_margin_right, 0.02, 0.35))
        self.roi_margin_top = float(_clamp(self.roi_margin_top, 0.02, 0.35))
        self.roi_margin_bottom = float(_clamp(self.roi_margin_bottom, 0.02, 0.40))
        self.multi_monitor = bool(self.multi_monitor)


@dataclass
class GestureConfig:
    """Normalized gesture thresholds, temporal validation, and cooldowns."""

    pinch_threshold_norm: float = 0.28
    pinch_release_threshold_norm: float = 0.38
    right_click_threshold_norm: float = 0.30
    double_click_threshold_norm: float = 0.32
    scroll_sensitivity: float = 45.0
    scroll_deadzone_norm: float = 0.015
    activation_delay_sec: float = 0.06
    click_cooldown_sec: float = 0.35
    double_click_cooldown_sec: float = 0.55
    drag_hold_delay_sec: float = 0.22
    pause_hold_sec: float = 0.45
    min_gesture_confidence: float = 0.70
    temporal_window_frames: int = 4

    def validate(self) -> None:
        """Ensure gesture thresholds and hysteresis remain consistent."""
        self.pinch_threshold_norm = float(_clamp(self.pinch_threshold_norm, 0.10, 0.70))
        self.pinch_release_threshold_norm = float(
            _clamp(
                self.pinch_release_threshold_norm,
                self.pinch_threshold_norm + 0.04,
                0.85,
            )
        )
        self.right_click_threshold_norm = float(
            _clamp(self.right_click_threshold_norm, 0.10, 0.70)
        )
        self.double_click_threshold_norm = float(
            _clamp(self.double_click_threshold_norm, 0.10, 0.75)
        )
        self.scroll_sensitivity = float(_clamp(self.scroll_sensitivity, 5.0, 200.0))
        self.scroll_deadzone_norm = float(_clamp(self.scroll_deadzone_norm, 0.002, 0.10))
        self.activation_delay_sec = float(_clamp(self.activation_delay_sec, 0.0, 0.50))
        self.click_cooldown_sec = float(_clamp(self.click_cooldown_sec, 0.10, 2.0))
        self.double_click_cooldown_sec = float(
            _clamp(self.double_click_cooldown_sec, 0.20, 2.5)
        )
        self.drag_hold_delay_sec = float(_clamp(self.drag_hold_delay_sec, 0.08, 1.0))
        self.pause_hold_sec = float(_clamp(self.pause_hold_sec, 0.15, 2.0))
        self.min_gesture_confidence = float(_clamp(self.min_gesture_confidence, 0.3, 0.99))
        self.temporal_window_frames = int(_clamp(self.temporal_window_frames, 1, 15))


@dataclass
class SafetyConfig:
    """Safety interlocks, emergency stop hotkey, and PyAutoGUI guards."""

    require_explicit_activation: bool = True
    enable_pyautogui_failsafe: bool = True
    emergency_stop_hotkey: str = "<ctrl>+<shift>+q"
    pause_toggle_hotkey: str = "<ctrl>+<shift>+p"
    release_buttons_on_tracking_loss: bool = True
    tracking_loss_timeout_sec: float = 0.50

    def validate(self) -> None:
        """Validate safety timeouts and hotkey strings."""
        self.tracking_loss_timeout_sec = float(
            _clamp(self.tracking_loss_timeout_sec, 0.10, 3.0)
        )
        if not self.emergency_stop_hotkey:
            self.emergency_stop_hotkey = "<ctrl>+<shift>+q"
        if not self.pause_toggle_hotkey:
            self.pause_toggle_hotkey = "<ctrl>+<shift>+p"


@dataclass
class UIConfig:
    """CustomTkinter desktop interface appearance and update cadence."""

    app_title: str = "AI VIRTUAL MOUSE"
    theme_mode: str = "dark"
    accent_color: str = "#00D4FF"
    window_width: int = 1360
    window_height: int = 840
    preview_fps_limit: int = 30
    show_roi_overlay: bool = True
    show_telemetry_overlay: bool = True

    def validate(self) -> None:
        """Validate window sizing and UI theme properties."""
        if self.theme_mode not in {"dark", "light", "system"}:
            self.theme_mode = "dark"
        self.window_width = int(_clamp(self.window_width, 960, 2560))
        self.window_height = int(_clamp(self.window_height, 640, 1440))
        self.preview_fps_limit = int(_clamp(self.preview_fps_limit, 10, 60))


@dataclass
class AppConfig:
    """Root application configuration aggregating all subsystem settings."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    hand_tracking: HandTrackingConfig = field(default_factory=HandTrackingConfig)
    cursor: CursorConfig = field(default_factory=CursorConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    def validate(self) -> "AppConfig":
        """Run validation across every nested configuration section."""
        self.camera.validate()
        self.hand_tracking.validate()
        self.cursor.validate()
        self.gesture.validate()
        self.safety.validate()
        self.ui.validate()
        return self

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        """Construct and validate an AppConfig from a dictionary, ignoring unknown keys."""

        def _build(dc_cls: type, section_name: str) -> Any:
            raw_section = data.get(section_name, {})
            if not isinstance(raw_section, dict):
                raw_section = {}
            valid_fields = dc_cls.__dataclass_fields__.keys()
            filtered = {k: v for k, v in raw_section.items() if k in valid_fields}
            return dc_cls(**filtered)

        config = cls(
            camera=_build(CameraConfig, "camera"),
            hand_tracking=_build(HandTrackingConfig, "hand_tracking"),
            cursor=_build(CursorConfig, "cursor"),
            gesture=_build(GestureConfig, "gesture"),
            safety=_build(SafetyConfig, "safety"),
            ui=_build(UIConfig, "ui"),
        )
        return config.validate()


def ensure_project_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for directory in (
        MODULES_DIR,
        INTERFACE_DIR,
        UTILS_DIR,
        ASSETS_DIR,
        ICONS_DIR,
        MODELS_DIR,
        TESTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def save_config(config: AppConfig, path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Persist validated configuration as formatted JSON."""
    config.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2)
    logger.info("Saved configuration to %s", path)
    return path


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load configuration from disk or create defaults when missing/corrupt."""
    ensure_project_directories()
    if not path.exists():
        default_cfg = AppConfig().validate()
        save_config(default_cfg, path)
        return default_cfg

    try:
        with path.open("r", encoding="utf-8") as handle:
            raw_data = json.load(handle)
        if not isinstance(raw_data, dict):
            raise ValueError("Configuration root JSON must be an object.")
        return AppConfig.from_dict(raw_data)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load config at %s (%s); using defaults.", path, exc)
        fallback = AppConfig().validate()
        save_config(fallback, path)
        return fallback


def reset_to_defaults(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Reset persisted configuration back to factory defaults."""
    default_cfg = AppConfig().validate()
    save_config(default_cfg, path)
    return default_cfg
