"""Phase 9 tests for GestureStateMachine, safety interlocks, and hotkeys."""

from __future__ import annotations

import pyautogui

from config import CursorConfig, GestureConfig, SafetyConfig
from modules.cursor_controller import CursorController
from modules.gesture_recognition import GesturePrediction, GestureType
from modules.gesture_state_machine import (
    FSMState,
    GestureStateMachine,
    SafetyHotkeyMonitor,
)
from modules.hand_detector import LandmarkPoint
from modules.mouse_actions import MouseActionExecutor, MouseActionType
from tests.test_phase7_clicks import _FakeMouseBackend
from utils.coordinate_mapping import ScreenBounds
from utils.geometry import FingerStates, HandGeometryFeatures


def _dummy_geometry(x: float = 0.5, y: float = 0.5) -> HandGeometryFeatures:
    """Create a minimal HandGeometryFeatures payload for FSM tests."""
    tip = LandmarkPoint(8, x, y, 0.0)
    return HandGeometryFeatures(
        hand_scale=0.25,
        finger_states=FingerStates(False, True, False, False, False),
        finger_angles_deg={"thumb": 90.0, "index": 175.0, "middle": 80.0, "ring": 80.0, "pinky": 80.0},
        normalized_distances={"thumb_index": 0.6},
        palm_center=(0.5, 0.6),
        thumb_tip=LandmarkPoint(4, 0.4, 0.6, 0.0),
        index_tip=tip,
        middle_tip=LandmarkPoint(12, 0.5, 0.6, 0.0),
        ring_tip=LandmarkPoint(16, 0.55, 0.6, 0.0),
        pinky_tip=LandmarkPoint(20, 0.6, 0.6, 0.0),
    )


def _pred(
    gesture: GestureType,
    scroll_delta: float = 0.0,
    x: float = 0.5,
    y: float = 0.5,
) -> GesturePrediction:
    geom = None if gesture == GestureType.NO_HAND else _dummy_geometry(x=x, y=y)
    return GesturePrediction(
        raw_gesture=gesture,
        stable_gesture=gesture,
        confidence=0.0 if gesture == GestureType.NO_HAND else 0.92,
        stability_score=1.0,
        scroll_delta=scroll_delta,
        geometry=geom,
        handedness="Right",
    )


def _build_fsm(
    require_explicit_activation: bool = True,
    fail_with: Exception | None = None,
) -> tuple[GestureStateMachine, _FakeMouseBackend, list[tuple[int, int]]]:
    moves: list[tuple[int, int]] = []
    backend = _FakeMouseBackend(fail_with=fail_with)
    g_cfg = GestureConfig(
        activation_delay_sec=0.05,
        click_cooldown_sec=0.10,
        double_click_cooldown_sec=0.20,
        drag_hold_delay_sec=0.20,
        pause_hold_sec=0.30,
    )
    s_cfg = SafetyConfig(
        require_explicit_activation=require_explicit_activation,
        release_buttons_on_tracking_loss=True,
        tracking_loss_timeout_sec=0.20,
    )
    cursor = CursorController(
        cursor_config=CursorConfig(dead_zone_px=0.0),
        screen_bounds=ScreenBounds(0, 0, 1920, 1080),
        move_fn=lambda x, y: moves.append((x, y)),
    )
    mouse = MouseActionExecutor(gesture_config=g_cfg, backend=backend, dry_run=False)
    fsm = GestureStateMachine(g_cfg, s_cfg, cursor_controller=cursor, mouse_executor=mouse)
    return fsm, backend, moves


def test_explicit_activation_and_pause_safety() -> None:
    """FSM blocks cursor/actions in STANDBY and PAUSED until explicitly resumed."""
    fsm, backend, moves = _build_fsm(require_explicit_activation=True)
    assert fsm.state == FSMState.STANDBY

    out = fsm.step(_pred(GestureType.MOVE_CURSOR), timestamp_sec=1.0)
    assert out.state == FSMState.STANDBY
    assert moves == []

    fsm.activate()
    out_move = fsm.step(_pred(GestureType.MOVE_CURSOR, x=0.6, y=0.4), timestamp_sec=1.1)
    assert out_move.state == FSMState.MOVING
    assert len(moves) == 1

    fsm.pause()
    assert fsm.state == FSMState.PAUSED
    out_paused = fsm.step(_pred(GestureType.MOVE_CURSOR, x=0.7, y=0.3), timestamp_sec=1.2)
    assert out_paused.state == FSMState.PAUSED
    assert len(moves) == 1  # No movement while paused

    fsm.resume()
    out_resumed = fsm.step(_pred(GestureType.MOVE_CURSOR, x=0.7, y=0.3), timestamp_sec=1.3)
    assert out_resumed.state == FSMState.MOVING
    assert len(moves) == 2


def test_left_tap_click_vs_hold_to_drag_and_tracking_loss_release() -> None:
    """Quick pinch triggers LEFT_CLICK; sustained pinch triggers DRAGGING and releases on loss."""
    fsm, backend, moves = _build_fsm(require_explicit_activation=False)

    # Short tap (0.08s >= activation_delay 0.05s, < drag_hold_delay 0.20s)
    fsm.step(_pred(GestureType.LEFT_PINCH), timestamp_sec=1.00)
    out_release = fsm.step(_pred(GestureType.MOVE_CURSOR), timestamp_sec=1.08)
    assert out_release.action_triggered == MouseActionType.LEFT_CLICK
    assert backend.events == [("click", "left")]

    # Sustained pinch >= 0.20s transitions to DRAGGING
    fsm.step(_pred(GestureType.LEFT_PINCH), timestamp_sec=2.00)
    out_drag = fsm.step(_pred(GestureType.LEFT_PINCH), timestamp_sec=2.25)
    assert out_drag.state == FSMState.DRAGGING
    assert out_drag.action_triggered == MouseActionType.DRAG_START

    # Cursor continues moving while dragging
    pre_moves = len(moves)
    fsm.step(_pred(GestureType.LEFT_PINCH, x=0.65, y=0.35), timestamp_sec=2.30)
    assert len(moves) == pre_moves + 1

    # Hand disappearance immediately releases held drag button
    out_lost = fsm.step(_pred(GestureType.NO_HAND), timestamp_sec=2.35)
    assert out_lost.action_triggered == MouseActionType.RELEASE_ALL
    assert out_lost.stats.is_dragging is False
    assert ("mouse_up", "left") in backend.events


def test_right_click_double_click_single_latch_and_scroll() -> None:
    """Right/double pinches trigger once per hold after activation_delay; scroll steps cleanly."""
    fsm, backend, _ = _build_fsm(require_explicit_activation=False)

    # Right pinch held across multiple frames fires only once
    fsm.step(_pred(GestureType.RIGHT_PINCH), timestamp_sec=1.00)
    r_fire = fsm.step(_pred(GestureType.RIGHT_PINCH), timestamp_sec=1.07)
    r_hold = fsm.step(_pred(GestureType.RIGHT_PINCH), timestamp_sec=1.25)
    assert r_fire.action_triggered == MouseActionType.RIGHT_CLICK
    assert r_hold.action_triggered == MouseActionType.NONE

    # Double pinch fires once
    fsm.step(_pred(GestureType.DOUBLE_PINCH), timestamp_sec=2.00)
    d_fire = fsm.step(_pred(GestureType.DOUBLE_PINCH), timestamp_sec=2.07)
    assert d_fire.action_triggered == MouseActionType.DOUBLE_CLICK

    # Scroll up
    s_out = fsm.step(_pred(GestureType.SCROLL_UP, scroll_delta=2.2), timestamp_sec=3.00)
    assert s_out.state == FSMState.SCROLLING
    assert s_out.action_triggered == MouseActionType.SCROLL_UP
    assert ("scroll", 2) in backend.events


def test_pause_fist_hold_toggles_without_oscillating() -> None:
    """Holding PAUSE_FIST past pause_hold_sec toggles pause once per hold."""
    fsm, _, _ = _build_fsm(require_explicit_activation=False)

    fsm.step(_pred(GestureType.PAUSE_FIST), timestamp_sec=1.00)
    assert fsm.state == FSMState.IDLE
    out_p = fsm.step(_pred(GestureType.PAUSE_FIST), timestamp_sec=1.35)
    assert out_p.state == FSMState.PAUSED
    # Continuing to hold the same fist must NOT immediately resume
    out_still = fsm.step(_pred(GestureType.PAUSE_FIST), timestamp_sec=1.80)
    assert out_still.state == FSMState.PAUSED

    # Relax fist then hold again to resume
    fsm.step(_pred(GestureType.NEUTRAL), timestamp_sec=1.90)
    fsm.step(_pred(GestureType.PAUSE_FIST), timestamp_sec=2.00)
    out_r = fsm.step(_pred(GestureType.PAUSE_FIST), timestamp_sec=2.35)
    assert out_r.state == FSMState.IDLE


def test_emergency_stop_and_failsafe_handling() -> None:
    """Emergency stop & PyAutoGUI FailSafeException lock FSM and release buttons."""
    fsm, _, _ = _build_fsm(
        require_explicit_activation=False,
        fail_with=pyautogui.FailSafeException("Corner"),
    )
    fsm.step(_pred(GestureType.RIGHT_PINCH), timestamp_sec=1.00)
    out = fsm.step(_pred(GestureType.RIGHT_PINCH), timestamp_sec=1.07)
    assert out.state == FSMState.EMERGENCY_STOPPED
    assert out.emergency_stopped is True

    # Calling emergency_stop directly also halts cleanly
    fsm.activate()
    fsm.emergency_stop("User pressed hotkey")
    assert fsm.state == FSMState.EMERGENCY_STOPPED


def test_safety_hotkey_monitor_lifecycle() -> None:
    """SafetyHotkeyMonitor starts and stops cleanly without leaking threads."""
    monitor = SafetyHotkeyMonitor(
        SafetyConfig(),
        on_emergency_stop=lambda: None,
        on_toggle_pause=lambda: None,
    )
    started = monitor.start()
    assert isinstance(started, bool)
    monitor.stop()
    assert monitor.is_running is False
