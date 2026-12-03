"""Live webcam + hand tracking pipeline and CustomTkinter video preview view."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from config import AppConfig
from interface.components import PALETTE, SectionHeader, StatCard
from modules.camera_manager import CameraError, CameraManager
from modules.cursor_controller import CursorController
from modules.gesture_recognition import GestureRecognizer, GestureType
from modules.gesture_state_machine import (
    FSMState,
    GestureStateMachine,
    SafetyHotkeyMonitor,
)
from modules.hand_detector import HandDetector, HandDetectorError
from modules.hand_landmarks import HandLandmarkVisualizer
from modules.mouse_actions import MouseActionExecutor, MouseActionStats
from modules.performance_monitor import PerformanceMonitor
from utils.helpers import FrameTimer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineTelemetry:
    """Thread-safe snapshot of live pipeline, FSM, camera, and action telemetry."""

    running: bool = False
    camera_connected: bool = False
    camera_fps: float = 0.0
    processing_fps: float = 0.0
    latency_ms: float = 0.0
    hand_count: int = 0
    active_hand: str = "None"
    active_hand_score: float = 0.0
    gesture: str = GestureType.NO_HAND.value
    gesture_confidence: float = 0.0
    fsm_state: str = FSMState.STANDBY.value
    control_enabled: bool = False
    paused: bool = False
    emergency_stopped: bool = False
    cursor_position: Optional[Tuple[int, int]] = None
    stats: MouseActionStats = MouseActionStats()
    status_message: str = "Stopped"
    last_error: Optional[str] = None


class VirtualMousePipeline:
    """Coordinates threaded camera capture, CV inference, FSM execution, and telemetry."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._camera = CameraManager(config.camera)
        self._detector: Optional[HandDetector] = None
        self._visualizer = HandLandmarkVisualizer(config.hand_tracking)
        self._recognizer = GestureRecognizer(config.gesture)
        self._cursor = CursorController(
            config.cursor,
            enable_pyautogui_failsafe=config.safety.enable_pyautogui_failsafe,
        )
        self._mouse = MouseActionExecutor(
            config.gesture,
            enable_pyautogui_failsafe=config.safety.enable_pyautogui_failsafe,
            dry_run=False,
        )
        self._fsm = GestureStateMachine(
            gesture_config=config.gesture,
            safety_config=config.safety,
            cursor_controller=self._cursor,
            mouse_executor=self._mouse,
            dispatch_cursor_moves=True,
        )
        self._perf = PerformanceMonitor(max_samples=180)
        self._timer = FrameTimer(window_size=30)
        self._hotkeys = SafetyHotkeyMonitor(
            safety_config=config.safety,
            on_emergency_stop=lambda: self.emergency_stop("Global emergency stop hotkey"),
            on_toggle_pause=self.toggle_pause,
        )

        self._latest_rgb_image: Optional[Image.Image] = None
        self._telemetry = PipelineTelemetry()
        self._show_landmark_ids = False

    @property
    def performance_monitor(self) -> PerformanceMonitor:
        """Expose PerformanceMonitor for charts and report export."""
        return self._perf

    @property
    def is_running(self) -> bool:
        """Return True while the pipeline worker thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def set_show_landmark_ids(self, show_ids: bool) -> None:
        """Toggle numeric 0-20 landmark ID rendering."""
        with self._lock:
            self._show_landmark_ids = bool(show_ids)

    def start(self, activate_control: bool = True) -> bool:
        """Start camera, MediaPipe HandLandmarker, hotkey listener, and processing loop."""
        with self._lock:
            self._fsm.reset_emergency_stop()
            if self.is_running:
                if activate_control:
                    self._fsm.activate()
                else:
                    self._fsm.deactivate()
                cam_status = self._camera.status
                self._telemetry = PipelineTelemetry(
                    running=True,
                    camera_connected=cam_status.connected,
                    camera_fps=cam_status.actual_fps,
                    fsm_state=self._fsm.state.value,
                    control_enabled=self._fsm.is_active,
                    paused=False,
                    emergency_stopped=False,
                    stats=self._mouse.stats,
                    status_message="Running" if self._fsm.is_active else "Standby",
                )
                return True

            try:
                self._stop_event.clear()
                self._timer.reset()
                self._detector = HandDetector(
                    self._config.hand_tracking,
                    running_mode="VIDEO",
                    auto_download_model=True,
                )
                self._camera.start()
                self._hotkeys.start()
                if activate_control:
                    self._fsm.activate()
                else:
                    self._fsm.deactivate()

                self._telemetry = PipelineTelemetry(
                    running=True,
                    camera_connected=True,
                    fsm_state=self._fsm.state.value,
                    control_enabled=self._fsm.is_active,
                    emergency_stopped=False,
                    status_message="Running",
                )
                self._thread = threading.Thread(
                    target=self._run_loop,
                    name="VirtualMousePipelineThread",
                    daemon=True,
                )
                self._thread.start()
                self._perf.record_event("Pipeline started")
                return True
            except (CameraError, HandDetectorError, Exception) as exc:  # noqa: BLE001
                logger.error("Failed to start VirtualMousePipeline: %s", exc)
                self._cleanup_resources()
                self._latest_rgb_image = None
                self._telemetry = PipelineTelemetry(
                    running=False,
                    camera_connected=False,
                    status_message="Start failed",
                    last_error=str(exc),
                )
                return False

    def stop(self) -> None:
        """Stop pipeline thread, release buttons, and close camera/MediaPipe."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.5)
        with self._lock:
            self._thread = None
            self._cleanup_resources()
            self._latest_rgb_image = None
            self._telemetry = PipelineTelemetry(
                running=False,
                camera_connected=False,
                fsm_state=FSMState.STANDBY.value,
                control_enabled=False,
                paused=False,
                emergency_stopped=False,
                stats=self._mouse.stats,
                status_message="Stopped",
            )
            self._perf.record_event("Pipeline stopped")

    def activate_control(self) -> None:
        """Enable virtual mouse desktop control (safely resetting any emergency stop)."""
        with self._lock:
            self._fsm.reset_emergency_stop()
            self._fsm.activate()
            self._perf.record_event("Control activated")

    def pause_control(self) -> None:
        """Pause virtual mouse cursor and actions."""
        self._fsm.pause()
        self._perf.record_event("Control paused")

    def resume_control(self) -> None:
        """Resume virtual mouse control from pause."""
        self._fsm.resume()
        self._perf.record_event("Control resumed")

    def toggle_pause(self) -> None:
        """Toggle pause state."""
        self._fsm.toggle_pause()

    def emergency_stop(self, reason: str = "UI Emergency Stop") -> None:
        """Immediately halt virtual mouse actions and release held buttons."""
        with self._lock:
            self._fsm.emergency_stop(reason)
            cam_status = self._camera.status
            self._telemetry = PipelineTelemetry(
                running=self.is_running,
                camera_connected=cam_status.connected,
                camera_fps=cam_status.actual_fps,
                processing_fps=self._telemetry.processing_fps,
                latency_ms=self._telemetry.latency_ms,
                hand_count=self._telemetry.hand_count,
                active_hand=self._telemetry.active_hand,
                active_hand_score=self._telemetry.active_hand_score,
                gesture=self._telemetry.gesture,
                gesture_confidence=self._telemetry.gesture_confidence,
                fsm_state=FSMState.EMERGENCY_STOPPED.value,
                control_enabled=False,
                paused=False,
                emergency_stopped=True,
                cursor_position=self._telemetry.cursor_position,
                stats=self._mouse.stats,
                status_message="Emergency stop active",
                last_error=cam_status.last_error,
            )
            self._perf.record_event(f"EMERGENCY STOP: {reason}")

    def reset_emergency_stop(self) -> None:
        """Reset emergency stop safely into STANDBY before re-activation."""
        with self._lock:
            self._fsm.reset_emergency_stop()
            cam_status = self._camera.status
            self._telemetry = PipelineTelemetry(
                running=self.is_running,
                camera_connected=cam_status.connected,
                camera_fps=cam_status.actual_fps,
                processing_fps=self._telemetry.processing_fps,
                latency_ms=self._telemetry.latency_ms,
                fsm_state=self._fsm.state.value,
                control_enabled=self._fsm.is_active,
                paused=False,
                emergency_stopped=False,
                stats=self._mouse.stats,
                status_message="Emergency stop reset (Standby)",
                last_error=cam_status.last_error,
            )
            self._perf.record_event("Emergency stop reset")

    def apply_config(self, config: AppConfig) -> None:
        """Propagate updated AppConfig across camera, CV, cursor, and gesture modules."""
        config.validate()
        with self._lock:
            camera_changed = (
                config.camera.camera_index != self._config.camera.camera_index
                or config.camera.frame_width != self._config.camera.frame_width
                or config.camera.frame_height != self._config.camera.frame_height
                or config.camera.flip_horizontal != self._config.camera.flip_horizontal
                or config.camera.target_fps != self._config.camera.target_fps
            )
            tracking_changed = (
                config.hand_tracking.min_hand_detection_confidence
                != self._config.hand_tracking.min_hand_detection_confidence
                or config.hand_tracking.min_hand_presence_confidence
                != self._config.hand_tracking.min_hand_presence_confidence
                or config.hand_tracking.min_tracking_confidence
                != self._config.hand_tracking.min_tracking_confidence
                or config.hand_tracking.max_num_hands != self._config.hand_tracking.max_num_hands
            )
            self._config = config
            self._visualizer.update_config(config.hand_tracking)
            self._recognizer.update_config(config.gesture)
            self._cursor.update_config(config.cursor)
            self._fsm.update_configs(config.gesture, config.safety)

            if camera_changed:
                self._camera.update_config(config.camera)

            if tracking_changed and self.is_running:
                if self._detector is not None:
                    self._detector.close()
                self._detector = HandDetector(
                    config.hand_tracking,
                    running_mode="VIDEO",
                    auto_download_model=True,
                )

    def get_snapshot(self) -> Tuple[PipelineTelemetry, Optional[Image.Image]]:
        """Return latest telemetry and PIL RGB preview image safely."""
        with self._lock:
            return self._telemetry, self._latest_rgb_image

    def _cleanup_resources(self) -> None:
        """Release hotkeys, FSM buttons, detector, and camera safely."""
        self._hotkeys.stop()
        self._fsm.shutdown()
        self._camera.stop()
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def _run_loop(self) -> None:
        """Background frame processing loop."""
        last_sequence = -1
        while not self._stop_event.is_set():
            packet = self._camera.read_latest_frame(copy=True)
            if packet is None or packet.sequence_id == last_sequence:
                self._stop_event.wait(0.004)
                continue

            last_sequence = packet.sequence_id
            loop_start = time.perf_counter()

            try:
                detector = self._detector
                if detector is None:
                    break
                result = detector.detect(packet.frame, timestamp_ms=packet.timestamp_ms)
                primary_hand = result.select_primary_hand(
                    self._config.hand_tracking.preferred_handedness
                )
                prediction = self._recognizer.recognize(primary_hand)
                fsm_out = self._fsm.step(prediction, timestamp_sec=time.monotonic())

                annotated = self._visualizer.draw(
                    packet.frame,
                    result,
                    primary_hand=primary_hand,
                    show_landmark_ids=self._show_landmark_ids,
                )
                if self._config.ui.show_roi_overlay:
                    tip_norm = (
                        (prediction.geometry.index_tip.x, prediction.geometry.index_tip.y)
                        if prediction.geometry is not None
                        else None
                    )
                    self._cursor.draw_control_roi(annotated, active_tip_norm=tip_norm)

                total_latency_ms = (time.perf_counter() - loop_start) * 1000.0
                self._timer.tick(processing_latency_ms=total_latency_ms)

                self._perf.record_frame(
                    fps=self._timer.fps,
                    latency_ms=self._timer.avg_latency_ms,
                    hand_detected=primary_hand is not None,
                    gesture=prediction.stable_gesture,
                    action_label=fsm_out.action_triggered.value,
                    confidence=prediction.confidence,
                )

                rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_frame)
                cam_status = self._camera.status
                cursor_pos = (
                    (fsm_out.cursor_update.screen_x, fsm_out.cursor_update.screen_y)
                    if fsm_out.cursor_update is not None
                    else self._cursor.last_position
                )

                with self._lock:
                    self._latest_rgb_image = pil_img
                    self._telemetry = PipelineTelemetry(
                        running=True,
                        camera_connected=cam_status.connected,
                        camera_fps=cam_status.actual_fps,
                        processing_fps=round(self._timer.fps, 1),
                        latency_ms=round(self._timer.avg_latency_ms, 1),
                        hand_count=result.hand_count,
                        active_hand=primary_hand.handedness if primary_hand else "None",
                        active_hand_score=primary_hand.handedness_score if primary_hand else 0.0,
                        gesture=prediction.stable_gesture.value,
                        gesture_confidence=prediction.confidence,
                        fsm_state=fsm_out.state.value,
                        control_enabled=fsm_out.control_enabled,
                        paused=fsm_out.paused,
                        emergency_stopped=fsm_out.emergency_stopped,
                        cursor_position=cursor_pos,
                        stats=fsm_out.stats,
                        status_message=fsm_out.status_message,
                        last_error=cam_status.last_error,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Pipeline frame error: %s", exc)
                with self._lock:
                    self._telemetry = PipelineTelemetry(
                        running=True,
                        camera_connected=self._camera.status.connected,
                        status_message="Processing error",
                        last_error=str(exc),
                    )
                self._stop_event.wait(0.05)


class VideoPreviewPanel(ctk.CTkFrame):
    """Reusable webcam preview frame rendering PIL images via CTkImage."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        preview_size: Tuple[int, int] = (640, 360),
    ) -> None:
        super().__init__(
            master,
            fg_color="#070A10",
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=12,
        )
        self._preview_size = preview_size
        self._ctk_image: Optional[ctk.CTkImage] = None

        self._video_label = ctk.CTkLabel(
            self,
            text="Camera Feed Offline\nClick 'Start Virtual Mouse' to begin live tracking",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=PALETTE.text_muted,
            width=preview_size[0],
            height=preview_size[1],
        )
        self._video_label.pack(expand=True, fill="both", padx=8, pady=8)

    def update_frame(self, pil_image: Optional[Image.Image], offline_text: str | None = None) -> None:
        """Display the latest RGB PIL image or an offline placeholder message."""
        if pil_image is None:
            self._ctk_image = None
            self._video_label.configure(
                image=None,
                text=offline_text or "Camera Feed Offline\nClick 'Start Virtual Mouse' to begin live tracking",
            )
            return

        if self._ctk_image is None:
            self._ctk_image = ctk.CTkImage(
                light_image=pil_image,
                dark_image=pil_image,
                size=self._preview_size,
            )
        else:
            self._ctk_image.configure(light_image=pil_image, dark_image=pil_image)

        self._video_label.configure(image=self._ctk_image, text="")


class LiveTrackingScreen(ctk.CTkFrame):
    """Dedicated high-resolution 21-point Live Hand Tracking view."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        on_toggle_ids: Callable[[bool], None],
        on_toggle_roi: Callable[[bool], None],
        initial_roi: bool = True,
        on_start: Optional[Callable[[], None]] = None,
        on_stop: Optional[Callable[[], None]] = None,
        on_reset_emergency: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        header_row = ctk.CTkFrame(self, fg_color="transparent")
        header_row.grid(row=0, column=0, padx=6, pady=(0, 8), sticky="ew")
        header_row.grid_columnconfigure(0, weight=1)

        SectionHeader(
            header_row,
            "Live Hand Tracking",
            "Full 21-landmark skeleton inspection, active ROI zone, and per-frame telemetry",
        ).grid(row=0, column=0, sticky="w")

        toggles = ctk.CTkFrame(header_row, fg_color="transparent")
        toggles.grid(row=0, column=1, sticky="e")

        self._ids_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            toggles,
            text="Landmark IDs (0-20)",
            variable=self._ids_var,
            command=lambda: on_toggle_ids(bool(self._ids_var.get())),
            progress_color=PALETTE.accent_cyan,
        ).pack(side="left", padx=10)

        self._roi_var = ctk.BooleanVar(value=initial_roi)
        ctk.CTkSwitch(
            toggles,
            text="Show ROI Box",
            variable=self._roi_var,
            command=lambda: on_toggle_roi(bool(self._roi_var.get())),
            progress_color=PALETTE.accent_cyan,
        ).pack(side="left", padx=10)

        # Control bar directly below page heading and above webcam preview
        ctrl_bar = ctk.CTkFrame(
            self,
            fg_color=PALETTE.bg_card,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=12,
        )
        ctrl_bar.grid(row=1, column=0, padx=6, pady=(0, 8), sticky="ew")
        ctrl_bar.grid_columnconfigure((0, 1, 2), weight=1)

        self._start_btn = ctk.CTkButton(
            ctrl_bar,
            text="START VIRTUAL MOUSE",
            command=on_start if on_start is not None else (lambda: None),
            fg_color=PALETTE.success,
            hover_color="#059669",
            text_color="#05130D",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=40,
        )
        self._start_btn.grid(row=0, column=0, padx=(12, 6), pady=10, sticky="ew")

        self._stop_btn = ctk.CTkButton(
            ctrl_bar,
            text="STOP VIRTUAL MOUSE",
            command=on_stop if on_stop is not None else (lambda: None),
            fg_color=PALETTE.bg_card_alt,
            hover_color="#2B3650",
            text_color=PALETTE.text_primary,
            font=ctk.CTkFont(size=13, weight="bold"),
            height=40,
            state="disabled",
        )
        self._stop_btn.grid(row=0, column=1, padx=6, pady=10, sticky="ew")

        self._reset_stop_btn = ctk.CTkButton(
            ctrl_bar,
            text="RESET EMERGENCY STOP",
            command=on_reset_emergency if on_reset_emergency is not None else (lambda: None),
            fg_color=PALETTE.bg_card_alt,
            hover_color="#2B3650",
            text_color=PALETTE.warning,
            font=ctk.CTkFont(size=12, weight="bold"),
            height=40,
            state="disabled",
        )
        self._reset_stop_btn.grid(row=0, column=2, padx=(6, 12), pady=10, sticky="ew")

        self.preview_panel = VideoPreviewPanel(self, preview_size=(840, 440))
        self.preview_panel.grid(row=2, column=0, padx=6, pady=4, sticky="nsew")

        cards = ctk.CTkFrame(self, fg_color="transparent")
        cards.grid(row=3, column=0, padx=6, pady=(8, 0), sticky="ew")
        for idx in range(4):
            cards.grid_columnconfigure(idx, weight=1)

        self._hand_card = StatCard(cards, "Active Hand", "None", "Waiting for detection")
        self._hand_card.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self._gesture_card = StatCard(cards, "Detected Gesture", "NO_HAND", "Confidence: 0%")
        self._gesture_card.grid(row=0, column=1, padx=6, sticky="ew")

        self._fsm_card = StatCard(cards, "State Machine", "STANDBY", "Control locked")
        self._fsm_card.grid(row=0, column=2, padx=6, sticky="ew")

        self._perf_card = StatCard(cards, "Latency / FPS", "0.0 ms", "0.0 FPS")
        self._perf_card.grid(row=0, column=3, padx=(6, 0), sticky="ew")

    def refresh(self, telemetry: PipelineTelemetry, pil_image: Optional[Image.Image]) -> None:
        """Update live video image, tracking controls, and KPI cards."""
        offline_msg = (
            f"Camera Error: {telemetry.last_error}"
            if telemetry.last_error and not telemetry.running
            else None
        )
        self.preview_panel.update_frame(pil_image, offline_text=offline_msg)

        can_start = (not telemetry.running) or telemetry.emergency_stopped or (not telemetry.control_enabled)
        self._start_btn.configure(state="normal" if can_start else "disabled")
        self._stop_btn.configure(state="normal" if telemetry.running else "disabled")
        self._reset_stop_btn.configure(
            state="normal" if telemetry.emergency_stopped else "disabled"
        )
        self._hand_card.set_value(
            telemetry.active_hand,
            f"Hands: {telemetry.hand_count} | Score: {telemetry.active_hand_score:.0%}",
        )
        self._gesture_card.set_value(
            telemetry.gesture,
            f"Confidence: {telemetry.gesture_confidence:.0%}",
        )
        self._fsm_card.set_value(
            telemetry.fsm_state,
            telemetry.status_message,
            color=PALETTE.warning if telemetry.paused else (
                PALETTE.danger if telemetry.emergency_stopped else PALETTE.success if telemetry.control_enabled else PALETTE.text_muted
            ),
        )
        self._perf_card.set_value(
            f"{telemetry.latency_ms:.1f} ms",
            f"Pipeline: {telemetry.processing_fps:.1f} FPS | Cam: {telemetry.camera_fps:.1f} FPS",
        )
