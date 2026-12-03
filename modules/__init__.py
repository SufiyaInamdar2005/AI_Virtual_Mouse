"""Core computer vision, gesture recognition, and mouse control modules."""

from modules.camera_manager import (
    CameraError,
    CameraManager,
    CameraStatus,
    FramePacket,
    list_available_cameras,
)
from modules.cursor_controller import CursorController, CursorUpdate
from modules.evaluator import (
    ConditionResult,
    EvaluationReport,
    run_full_evaluation,
    save_evaluation_charts,
    save_evaluation_json,
)
from modules.gesture_recognition import (
    GesturePrediction,
    GestureRecognizer,
    GestureType,
)
from modules.gesture_state_machine import (
    FSMOutput,
    FSMState,
    GestureStateMachine,
    SafetyHotkeyMonitor,
)
from modules.hand_detector import (
    DetectedHand,
    HandDetectionResult,
    HandDetector,
    HandDetectorError,
    LandmarkPoint,
    ensure_hand_landmarker_model,
)
from modules.hand_landmarks import (
    FINGER_CHAINS,
    FINGER_COLORS_BGR,
    FINGERTIP_IDS,
    HAND_CONNECTIONS,
    HandAnatomy,
    HandLandmarkID,
    HandLandmarkVisualizer,
)
from modules.mouse_actions import (
    MouseActionExecutor,
    MouseActionStats,
    MouseActionType,
    MouseBackend,
    PyAutoGUIMouseBackend,
)
from modules.performance_monitor import PerformanceMonitor, PerformanceSnapshot

__all__ = [
    "CameraError",
    "CameraManager",
    "CameraStatus",
    "ConditionResult",
    "CursorController",
    "CursorUpdate",
    "DetectedHand",
    "EvaluationReport",
    "FINGER_CHAINS",
    "FINGER_COLORS_BGR",
    "FINGERTIP_IDS",
    "FSMOutput",
    "FSMState",
    "FramePacket",
    "GesturePrediction",
    "GestureRecognizer",
    "GestureStateMachine",
    "GestureType",
    "HAND_CONNECTIONS",
    "HandAnatomy",
    "HandDetectionResult",
    "HandDetector",
    "HandDetectorError",
    "HandLandmarkID",
    "HandLandmarkVisualizer",
    "LandmarkPoint",
    "MouseActionExecutor",
    "MouseActionStats",
    "MouseActionType",
    "MouseBackend",
    "PerformanceMonitor",
    "PerformanceSnapshot",
    "PyAutoGUIMouseBackend",
    "SafetyHotkeyMonitor",
    "ensure_hand_landmarker_model",
    "list_available_cameras",
    "run_full_evaluation",
    "save_evaluation_charts",
    "save_evaluation_json",
]
