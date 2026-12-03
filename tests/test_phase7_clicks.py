"""Phase 7 tests for debounced left-click, right-click, and double-click execution."""

from __future__ import annotations

import pyautogui
import pytest

from config import GestureConfig
from modules.mouse_actions import MouseActionExecutor, MouseActionType


class _FakeMouseBackend:
    """In-memory MouseBackend recording all OS-level calls deterministically."""

    def __init__(self, fail_with: Exception | None = None) -> None:
        self.events: list[tuple[str, str | int]] = []
        self.fail_with = fail_with

    def _maybe_fail(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with

    def click(self, button: str = "left") -> None:
        self._maybe_fail()
        self.events.append(("click", button))

    def double_click(self, button: str = "left") -> None:
        self._maybe_fail()
        self.events.append(("double_click", button))

    def mouse_down(self, button: str = "left") -> None:
        self._maybe_fail()
        self.events.append(("mouse_down", button))

    def mouse_up(self, button: str = "left") -> None:
        self._maybe_fail()
        self.events.append(("mouse_up", button))

    def scroll(self, clicks: int) -> None:
        self._maybe_fail()
        self.events.append(("scroll", clicks))


def test_clicks_and_cooldown_debouncing() -> None:
    """Executor fires left/right/double clicks once per cooldown window."""
    backend = _FakeMouseBackend()
    cfg = GestureConfig(click_cooldown_sec=0.35, double_click_cooldown_sec=0.55)
    executor = MouseActionExecutor(gesture_config=cfg, backend=backend, dry_run=False)

    assert executor.left_click(now=1.0) is True
    # Immediate repeat within cooldown is suppressed
    assert executor.left_click(now=1.15) is False
    # After cooldown expires, second click executes
    assert executor.left_click(now=1.40) is True

    assert executor.right_click(now=2.0) is True
    assert executor.right_click(now=2.10) is False

    assert executor.double_click(now=3.0) is True
    # Single left click right after double click is suppressed by cooldown
    assert executor.left_click(now=3.10) is False
    assert executor.double_click(now=3.70) is True

    stats = executor.stats
    assert stats.left_clicks == 2
    assert stats.right_clicks == 1
    assert stats.double_clicks == 2
    assert stats.total_clicks == 5
    assert stats.last_action == MouseActionType.DOUBLE_CLICK
    assert backend.events == [
        ("click", "left"),
        ("click", "left"),
        ("click", "right"),
        ("double_click", "left"),
        ("double_click", "left"),
    ]


def test_dry_run_mode_tracks_stats_without_backend_calls() -> None:
    """Dry-run mode increments counters while never calling OS backend."""
    backend = _FakeMouseBackend()
    executor = MouseActionExecutor(
        gesture_config=GestureConfig(click_cooldown_sec=0.10),
        backend=backend,
        dry_run=True,
    )
    assert executor.left_click(now=1.0) is True
    assert executor.right_click(now=1.2) is True
    assert executor.double_click(now=2.0) is True

    assert backend.events == []
    assert executor.stats.total_clicks == 3

    executor.reset_counters()
    assert executor.stats.total_clicks == 0
    assert executor.stats.last_action == MouseActionType.NONE


def test_pyautogui_failsafe_and_error_propagation() -> None:
    """FailSafeException propagates explicitly and OS errors wrap cleanly."""
    fs_backend = _FakeMouseBackend(fail_with=pyautogui.FailSafeException("Corner failsafe"))
    fs_exec = MouseActionExecutor(backend=fs_backend, dry_run=False)
    with pytest.raises(pyautogui.FailSafeException):
        fs_exec.left_click(now=1.0)

    err_backend = _FakeMouseBackend(fail_with=OSError("Display locked"))
    err_exec = MouseActionExecutor(backend=err_backend, dry_run=False)
    with pytest.raises(RuntimeError):
        err_exec.right_click(now=1.0)
