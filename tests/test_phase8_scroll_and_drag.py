"""Phase 8 tests for fractional scrolling and drag-and-drop lifecycle."""

from __future__ import annotations

from config import GestureConfig
from modules.mouse_actions import MouseActionExecutor, MouseActionType
from tests.test_phase7_clicks import _FakeMouseBackend


def test_fractional_scroll_accumulation_up_and_down() -> None:
    """Sub-unit deltas accumulate smoothly and emit signed integer scroll steps."""
    backend = _FakeMouseBackend()
    executor = MouseActionExecutor(gesture_config=GestureConfig(), backend=backend, dry_run=False)

    # Accumulate positive fractional upward scroll deltas
    assert executor.scroll(0.45, now=1.0) == 0
    assert executor.scroll(0.45, now=1.03) == 0
    assert executor.scroll(0.45, now=1.06) == 1
    assert executor.stats.last_action == MouseActionType.SCROLL_UP

    # Reset accumulator cleanly and test downward scroll
    executor.reset_scroll_accumulator()
    assert executor.scroll(-2.4, now=1.10) == -2
    assert executor.scroll(-0.8, now=1.13) == -1
    assert executor.stats.last_action == MouseActionType.SCROLL_DOWN
    assert executor.stats.scroll_actions == 3
    assert backend.events == [("scroll", 1), ("scroll", -2), ("scroll", -1)]


def test_drag_and_drop_lifecycle_and_safety_guards() -> None:
    """start_drag holds left button, blocks conflicting clicks/scrolls, and end_drag releases."""
    backend = _FakeMouseBackend()
    executor = MouseActionExecutor(
        gesture_config=GestureConfig(click_cooldown_sec=0.05),
        backend=backend,
        dry_run=False,
    )

    assert executor.start_drag(now=1.0) is True
    # Repeated start_drag while dragging is a safe no-op
    assert executor.start_drag(now=1.1) is False
    assert executor.stats.is_dragging is True
    assert executor.stats.drag_operations == 1

    # Conflicting clicks and scroll are blocked while dragging
    assert executor.left_click(now=1.2) is False
    assert executor.right_click(now=1.2) is False
    assert executor.double_click(now=1.2) is False
    assert executor.scroll(3.0, now=1.2) == 0

    assert executor.end_drag(now=1.5) is True
    assert executor.end_drag(now=1.6) is False
    assert executor.stats.is_dragging is False
    assert executor.stats.last_action == MouseActionType.DRAG_END
    assert backend.events == [("mouse_down", "left"), ("mouse_up", "left")]


def test_release_all_buttons_and_dry_run_switch_release_held_drag() -> None:
    """Emergency release_all_buttons and switching to dry-run must release held buttons."""
    backend = _FakeMouseBackend()
    executor = MouseActionExecutor(backend=backend, dry_run=False)

    executor.start_drag(now=1.0)
    assert executor.stats.is_dragging is True

    # Switching to dry_run must release the OS button first
    executor.set_dry_run(True)
    assert executor.stats.is_dragging is False
    assert backend.events == [("mouse_down", "left"), ("mouse_up", "left")]

    # Test explicit release_all_buttons
    executor.set_dry_run(False)
    executor.start_drag(now=2.0)
    assert executor.release_all_buttons() is True
    assert executor.release_all_buttons() is False
    assert executor.stats.is_dragging is False
    assert executor.stats.last_action == MouseActionType.RELEASE_ALL
