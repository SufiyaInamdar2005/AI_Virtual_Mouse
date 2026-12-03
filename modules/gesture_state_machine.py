"""Finite-state machine (FSM) for conflict-free gesture execution and safety interlocks."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import pyautogui
from pynput import keyboard

from config import GestureConfig, SafetyConfig
from modules.cursor_controller import CursorController, CursorUpdate
from modules.gesture_recognition import GesturePrediction, GestureType
from modules.mouse_actions import MouseActionExecutor, MouseActionStats, MouseActionType

logger = logging.getLogger(__name__)


class FSMState(str, Enum):
    """Operational states of the AI Virtual Mouse gesture state machine."""

    STANDBY = "STANDBY"
    IDLE = "IDLE"
    MOVING = "MOVING"
    LEFT_PINCH_ARMED = "LEFT_PINCH_ARMED"
    DRAGGING = "DRAGGING"
    RIGHT_PINCH_ARMED = "RIGHT_PINCH_ARMED"
    DOUBLE_PINCH_ARMED = "DOUBLE_PINCH_ARMED"
    SCROLLING = "SCROLLING"
    PAUSED = "PAUSED"
    EMERGENCY_STOPPED = "EMERGENCY_STOPPED"


@dataclass(frozen=True)
class FSMOutput:
    """Per-frame decision and telemetry emitted by GestureStateMachine.step()."""

    state: FSMState
    gesture: GestureType
    action_triggered: MouseActionType
    cursor_update: Optional[CursorUpdate]
    stats: MouseActionStats
    control_enabled: bool
    paused: bool
    emergency_stopped: bool
    status_message: str


class SafetyHotkeyMonitor:
    """Global keyboard shortcut listener for emergency stop and pause/resume."""

    def __init__(
        self,
        safety_config: SafetyConfig,
        on_emergency_stop: Callable[[], None],
        on_toggle_pause: Callable[[], None],
    ) -> None:
        self._config = safety_config
        self._on_emergency_stop = on_emergency_stop
        self._on_toggle_pause = on_toggle_pause
        self._listener: Optional[keyboard.GlobalHotKeys] = None
        self._lock = threading.RLock()

    @property
    def is_running(self) -> bool:
        """Return True when the global hotkey listener is active."""
        with self._lock:
            return self._listener is not None and self._listener.is_alive()

    def start(self) -> bool:
        """Start background global hotkey listener; returns False if unavailable."""
        with self._lock:
            if self.is_running:
                return True
            try:
                hotkeys = {
                    self._config.emergency_stop_hotkey: self._on_emergency_stop,
                    self._config.pause_toggle_hotkey: self._on_toggle_pause,
                }
                listener = keyboard.GlobalHotKeys(hotkeys)
                listener.daemon = True
                listener.start()
                self._listener = listener
                logger.info(
                    "SafetyHotkeyMonitor started (stop=%s, pause=%s)",
                    self._config.emergency_stop_hotkey,
                    self._config.pause_toggle_hotkey,
                )
                return True
            except Exception as exc:  # noqa: BLE001
                logger.warning("Global hotkey listener unavailable: %s", exc)
                self._listener = None
                return False

    def stop(self) -> None:
        """Stop the global hotkey listener cleanly."""
        with self._lock:
            if self._listener is not None:
                try:
                    self._listener.stop()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Error stopping hotkey listener: %s", exc)
                finally:
                    self._listener = None


class GestureStateMachine:
    """Deterministic FSM coordinating gestures, cursor control, actions, and safety."""

    def __init__(
        self,
        gesture_config: Optional[GestureConfig] = None,
        safety_config: Optional[SafetyConfig] = None,
        cursor_controller: Optional[CursorController] = None,
        mouse_executor: Optional[MouseActionExecutor] = None,
        dispatch_cursor_moves: bool = True,
    ) -> None:
        self._gesture_cfg = gesture_config or GestureConfig()
        self._gesture_cfg.validate()
        self._safety_cfg = safety_config or SafetyConfig()
        self._safety_cfg.validate()

        self._cursor = cursor_controller or CursorController(
            enable_pyautogui_failsafe=self._safety_cfg.enable_pyautogui_failsafe
        )
        self._mouse = mouse_executor or MouseActionExecutor(
            gesture_config=self._gesture_cfg,
            enable_pyautogui_failsafe=self._safety_cfg.enable_pyautogui_failsafe,
        )
        self._dispatch_cursor_moves = bool(dispatch_cursor_moves)
        self._lock = threading.RLock()

        self._activated: bool = not self._safety_cfg.require_explicit_activation
        self._paused: bool = False
        self._emergency_stopped: bool = False
        self._state: FSMState = FSMState.IDLE if self._activated else FSMState.STANDBY

        # Temporal hold trackers
        self._left_pinch_since: Optional[float] = None
        self._right_pinch_since: Optional[float] = None
        self._right_fired_for_hold: bool = False
        self._double_pinch_since: Optional[float] = None
        self._double_fired_for_hold: bool = False
        self._pause_fist_since: Optional[float] = None
        self._pause_toggled_for_hold: bool = False
        self._no_hand_since: Optional[float] = None

    @property
    def state(self) -> FSMState:
        """Current finite-state machine state."""
        with self._lock:
            return self._state

    @property
    def is_active(self) -> bool:
        """Return True when control is activated, unpaused, and not stopped."""
        with self._lock:
            return self._activated and not self._paused and not self._emergency_stopped

    def update_configs(
        self,
        gesture_config: Optional[GestureConfig] = None,
        safety_config: Optional[SafetyConfig] = None,
    ) -> None:
        """Update gesture and safety configuration dynamically."""
        with self._lock:
            if gesture_config is not None:
                gesture_config.validate()
                self._gesture_cfg = gesture_config
                self._mouse.update_config(gesture_config)
            if safety_config is not None:
                safety_config.validate()
                self._safety_cfg = safety_config

    def activate(self) -> None:
        """Explicitly enable virtual mouse control (clears standby/emergency stop)."""
        with self._lock:
            self._activated = True
            self._paused = False
            self._emergency_stopped = False
            self._clear_hold_timers()
            self._state = FSMState.IDLE
            logger.info("GestureStateMachine activated.")

    def deactivate(self) -> None:
        """Return to STANDBY and release any held mouse buttons."""
        with self._lock:
            self._activated = False
            self._paused = False
            self._release_resources()
            self._state = FSMState.STANDBY
            logger.info("GestureStateMachine deactivated (STANDBY).")

    def pause(self) -> None:
        """Pause virtual mouse cursor and actions safely."""
        with self._lock:
            if not self._activated or self._emergency_stopped:
                return
            self._paused = True
            self._release_resources()
            self._state = FSMState.PAUSED
            logger.info("GestureStateMachine paused.")

    def resume(self) -> None:
        """Resume virtual mouse control from PAUSED state."""
        with self._lock:
            if not self._activated or self._emergency_stopped:
                return
            self._paused = False
            self._clear_hold_timers()
            self._state = FSMState.IDLE
            logger.info("GestureStateMachine resumed.")

    def toggle_pause(self) -> None:
        """Toggle between active and paused states."""
        with self._lock:
            if self._paused:
                self.resume()
            else:
                self.pause()

    def emergency_stop(self, reason: str = "Emergency stop triggered") -> None:
        """Immediately halt all mouse control and release any held mouse buttons."""
        with self._lock:
            self._emergency_stopped = True
            self._activated = False
            self._paused = False
            self._release_resources()
            self._state = FSMState.EMERGENCY_STOPPED
            logger.warning("EMERGENCY STOP: %s", reason)

    def reset_emergency_stop(self) -> None:
        """Clear an active emergency stop into safe STANDBY before activation."""
        with self._lock:
            if not self._emergency_stopped:
                return
            self._emergency_stopped = False
            self._activated = False
            self._paused = False
            self._release_resources()
            self._state = FSMState.STANDBY
            logger.info("Emergency stop reset to STANDBY.")

    def shutdown(self) -> None:
        """Release all buttons and reset state before application exit."""
        with self._lock:
            self._release_resources()
            self._activated = False
            self._paused = False
            self._emergency_stopped = False
            self._state = FSMState.STANDBY

    def step(
        self,
        prediction: GesturePrediction,
        timestamp_sec: Optional[float] = None,
    ) -> FSMOutput:
        """Advance the FSM by one frame and execute safe cursor/mouse actions."""
        now = timestamp_sec if timestamp_sec is not None else time.monotonic()
        with self._lock:
            gesture = prediction.stable_gesture
            action = MouseActionType.NONE
            cursor_update: Optional[CursorUpdate] = None

            if self._emergency_stopped:
                self._state = FSMState.EMERGENCY_STOPPED
                return self._build_output(gesture, action, cursor_update, "Emergency stop active")

            if not self._activated:
                self._state = FSMState.STANDBY
                return self._build_output(gesture, action, cursor_update, "Standby - activate to control")

            # Handle pause/resume gesture even while PAUSED
            pause_toggled = self._handle_pause_fist_hold(gesture, now)
            if pause_toggled:
                if self._paused:
                    self._resume_internal()
                    return self._build_output(gesture, action, cursor_update, "Resumed via fist gesture")
                self._pause_internal()
                return self._build_output(gesture, action, cursor_update, "Paused via fist gesture")

            if self._paused:
                self._state = FSMState.PAUSED
                return self._build_output(gesture, action, cursor_update, "Control paused")

            # Tracking loss or missing geometry handling
            if gesture == GestureType.NO_HAND or prediction.geometry is None:
                return self._handle_tracking_loss(gesture, now)

            self._no_hand_since = None
            tip = prediction.geometry.index_tip

            try:
                # Active drag takes precedence until thumb-index pinch separates
                if self._mouse.stats.is_dragging:
                    if gesture == GestureType.LEFT_PINCH:
                        cursor_update = self._cursor.update_cursor(
                            tip.x,
                            tip.y,
                            timestamp_sec=now,
                            active=True,
                            dispatch_os_move=self._dispatch_cursor_moves,
                        )
                        self._state = FSMState.DRAGGING
                        return self._build_output(gesture, action, cursor_update, "Dragging")
                    if self._mouse.end_drag(now=now):
                        action = MouseActionType.DRAG_END
                    self._left_pinch_since = None
                    self._state = FSMState.IDLE
                    return self._build_output(gesture, action, cursor_update, "Drag released")

                # Evaluate LEFT_PINCH (tap click vs hold-to-drag)
                if gesture == GestureType.LEFT_PINCH:
                    self._reset_non_left_holds()
                    self._mouse.reset_scroll_accumulator()
                    if self._left_pinch_since is None:
                        self._left_pinch_since = now
                        self._state = FSMState.LEFT_PINCH_ARMED
                        return self._build_output(gesture, action, cursor_update, "Left pinch armed")
                    if now - self._left_pinch_since >= self._gesture_cfg.drag_hold_delay_sec:
                        if self._mouse.start_drag(now=now):
                            action = MouseActionType.DRAG_START
                        self._state = FSMState.DRAGGING
                        return self._build_output(gesture, action, cursor_update, "Drag started")
                    self._state = FSMState.LEFT_PINCH_ARMED
                    return self._build_output(gesture, action, cursor_update, "Left pinch holding")

                # Releasing LEFT_PINCH before drag_hold_delay_sec triggers a single LEFT_CLICK
                if self._left_pinch_since is not None:
                    held_duration = now - self._left_pinch_since
                    self._left_pinch_since = None
                    if held_duration >= self._gesture_cfg.activation_delay_sec:
                        if self._mouse.left_click(now=now):
                            action = MouseActionType.LEFT_CLICK

                # Evaluate RIGHT_PINCH (single trigger per gesture hold after activation delay)
                if gesture == GestureType.RIGHT_PINCH:
                    self._double_pinch_since = None
                    self._double_fired_for_hold = False
                    self._mouse.reset_scroll_accumulator()
                    if self._right_pinch_since is None:
                        self._right_pinch_since = now
                        self._right_fired_for_hold = False
                    elif (
                        not self._right_fired_for_hold
                        and now - self._right_pinch_since >= self._gesture_cfg.activation_delay_sec
                    ):
                        if self._mouse.right_click(now=now):
                            action = MouseActionType.RIGHT_CLICK
                        self._right_fired_for_hold = True
                    self._state = FSMState.RIGHT_PINCH_ARMED
                    return self._build_output(gesture, action, cursor_update, "Right click")
                self._right_pinch_since = None
                self._right_fired_for_hold = False

                # Evaluate DOUBLE_PINCH (single trigger per gesture hold after activation delay)
                if gesture == GestureType.DOUBLE_PINCH:
                    self._mouse.reset_scroll_accumulator()
                    if self._double_pinch_since is None:
                        self._double_pinch_since = now
                        self._double_fired_for_hold = False
                    elif (
                        not self._double_fired_for_hold
                        and now - self._double_pinch_since >= self._gesture_cfg.activation_delay_sec
                    ):
                        if self._mouse.double_click(now=now):
                            action = MouseActionType.DOUBLE_CLICK
                        self._double_fired_for_hold = True
                    self._state = FSMState.DOUBLE_PINCH_ARMED
                    return self._build_output(gesture, action, cursor_update, "Double click")
                self._double_pinch_since = None
                self._double_fired_for_hold = False

                # Evaluate SCROLL gestures
                if gesture in (
                    GestureType.SCROLL_READY,
                    GestureType.SCROLL_UP,
                    GestureType.SCROLL_DOWN,
                ):
                    if gesture in (GestureType.SCROLL_UP, GestureType.SCROLL_DOWN):
                        clicks = self._mouse.scroll(prediction.scroll_delta, now=now)
                        if clicks > 0:
                            action = MouseActionType.SCROLL_UP
                        elif clicks < 0:
                            action = MouseActionType.SCROLL_DOWN
                    self._state = FSMState.SCROLLING
                    return self._build_output(gesture, action, cursor_update, "Scroll mode")

                self._mouse.reset_scroll_accumulator()

                # Evaluate MOVE_CURSOR
                if gesture == GestureType.MOVE_CURSOR:
                    cursor_update = self._cursor.update_cursor(
                        tip.x,
                        tip.y,
                        timestamp_sec=now,
                        active=True,
                        dispatch_os_move=self._dispatch_cursor_moves,
                    )
                    self._state = FSMState.MOVING
                    return self._build_output(gesture, action, cursor_update, "Moving cursor")

                self._state = FSMState.IDLE
                return self._build_output(gesture, action, cursor_update, "Idle")

            except pyautogui.FailSafeException:
                self.emergency_stop("PyAutoGUI corner fail-safe triggered")
                return self._build_output(
                    gesture,
                    MouseActionType.RELEASE_ALL,
                    None,
                    "Emergency stop (PyAutoGUI fail-safe)",
                )

    def _handle_pause_fist_hold(self, gesture: GestureType, now: float) -> bool:
        """Return True once when PAUSE_FIST is held across pause_hold_sec."""
        if gesture != GestureType.PAUSE_FIST:
            self._pause_fist_since = None
            self._pause_toggled_for_hold = False
            return False

        if self._pause_fist_since is None:
            self._pause_fist_since = now
            return False

        if (
            not self._pause_toggled_for_hold
            and now - self._pause_fist_since >= self._gesture_cfg.pause_hold_sec
        ):
            self._pause_toggled_for_hold = True
            return True
        return False

    def _handle_tracking_loss(self, gesture: GestureType, now: float) -> FSMOutput:
        """Safely release held buttons and reset smoothers when hand disappears."""
        action = MouseActionType.NONE
        if self._no_hand_since is None:
            self._no_hand_since = now

        if self._safety_cfg.release_buttons_on_tracking_loss:
            if self._mouse.release_all_buttons():
                action = MouseActionType.RELEASE_ALL

        if now - self._no_hand_since >= self._safety_cfg.tracking_loss_timeout_sec:
            self._cursor.reset()
            self._mouse.reset_scroll_accumulator()
            self._clear_hold_timers()

        self._state = FSMState.IDLE
        return self._build_output(gesture, action, None, "Hand not detected")

    def _pause_internal(self) -> None:
        self._paused = True
        self._release_resources()
        self._state = FSMState.PAUSED

    def _resume_internal(self) -> None:
        self._paused = False
        self._clear_hold_timers()
        self._state = FSMState.IDLE

    def _reset_non_left_holds(self) -> None:
        self._right_pinch_since = None
        self._right_fired_for_hold = False
        self._double_pinch_since = None
        self._double_fired_for_hold = False

    def _clear_hold_timers(self) -> None:
        self._left_pinch_since = None
        self._reset_non_left_holds()
        self._no_hand_since = None

    def _release_resources(self) -> None:
        self._clear_hold_timers()
        self._mouse.release_all_buttons()
        self._mouse.reset_scroll_accumulator()
        self._cursor.reset()

    def _build_output(
        self,
        gesture: GestureType,
        action: MouseActionType,
        cursor_update: Optional[CursorUpdate],
        message: str,
    ) -> FSMOutput:
        return FSMOutput(
            state=self._state,
            gesture=gesture,
            action_triggered=action,
            cursor_update=cursor_update,
            stats=self._mouse.stats,
            control_enabled=self.is_active,
            paused=self._paused,
            emergency_stopped=self._emergency_stopped,
            status_message=message,
        )
