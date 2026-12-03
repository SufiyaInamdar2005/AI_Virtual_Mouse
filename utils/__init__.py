"""Shared utility helpers, geometry, smoothing, and coordinate mapping."""

from utils.coordinate_mapping import (
    CoordinateMapper,
    ScreenBounds,
    calibrate_roi_margins,
    detect_primary_screen_bounds,
    detect_screen_bounds,
    lerp,
)
from utils.geometry import (
    FingerStates,
    HandGeometryFeatures,
    angle_between_points,
    compute_hand_scale,
    compute_palm_center,
    euclidean_distance_2d,
    euclidean_distance_3d,
    extract_hand_geometry,
    mean_point,
    normalize_landmarks_to_hand_frame,
)
from utils.helpers import (
    EnvironmentStatus,
    FrameTimer,
    ThreadSafeState,
    check_environment,
    safe_execute,
    setup_logging,
)
from utils.smoothing import (
    BaseFilter2D,
    ExponentialSmoother2D,
    MovingAverageFilter2D,
    OneEuroFilter2D,
    create_filter_from_config,
)

__all__ = [
    "BaseFilter2D",
    "CoordinateMapper",
    "EnvironmentStatus",
    "ExponentialSmoother2D",
    "FingerStates",
    "FrameTimer",
    "HandGeometryFeatures",
    "MovingAverageFilter2D",
    "OneEuroFilter2D",
    "ScreenBounds",
    "ThreadSafeState",
    "angle_between_points",
    "calibrate_roi_margins",
    "check_environment",
    "compute_hand_scale",
    "compute_palm_center",
    "create_filter_from_config",
    "detect_primary_screen_bounds",
    "detect_screen_bounds",
    "euclidean_distance_2d",
    "euclidean_distance_3d",
    "extract_hand_geometry",
    "lerp",
    "mean_point",
    "normalize_landmarks_to_hand_frame",
    "safe_execute",
    "setup_logging",
]
