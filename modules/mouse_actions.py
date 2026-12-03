"""Safe PyAutoGUI mouse action execution, cooldown debouncing, and action telemetry."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Protocol

import pyautogui

from config import GestureConfig

logger = logging.getLogger(__name__)


class MouseActionType(str, Enum):
    """Discrete mouse operations executed by MouseActionExecutor."""

    NONE = "NONE"
    LEFT_CLICK = "LEFT_CLICK"
    RIGHT_CLICK = "RIGHT_CLICK"
    DOUBLE_CLICK = "DOUBLE_CLICK"
    SCROLL_UP = "SCROLL_UP"
    SCROLL_DOWN = "SCROLL_DOWN"
    DRAG_START = "DRAG_START"
    DRAG_END = "DRAG_END"
    RELEASE_ALL = "RELEASE_ALL"


class MouseBackend(Protocol):
    """Protocol abstracting low-level OS mouse calls for safe testing."""

    def click(self, button: str = "left") -> None:
        """Perform a single mouse click."""

    def double_click(self, button: str = "left") -> None:
        """Perform a double click."""

    def mouse_down(self, button: str = "left") -> None:
        """Press and hold a mouse button."""

    def mouse_up(self, button: str = "left") -> None:
        """Release a held mouse button."""

    def scroll(self, clicks: int) -> None:
        """Scroll vertically by integer wheel clicks."""


class PyAutoGUIMouseBackend:
    """Live OS mouse backend powered by PyAutoGUI with zero artificial pause."""

    def __init__(self, enable_failsafe: bool = True) -> None:
        pyautogui.FAILSAFE = bool(enable_failsafe)
        pyautogui.PAUSE = 0.0

    def click(self, button: str = "left") -> None:
        pyautogui.click(button=button, _pause=False)

    def double_click(self, button: str = "left") -> None:
        pyautogui.doubleClick(button=button, _pause=False)

    def mouse_down(self, button: str = "left") -> None:
        pyautogui.mouseDown(button=button, _pause=False)

    def mouse_up(self, button: str = "left") -> None:
        pyautogui.mouseUp(button=button, _pause=False)

    def scroll(self, clicks: int) -> None:
        pyautogui.scroll(int(clicks), _pause=False)


@dataclass(frozen=True)
class MouseActionStats:
    """Cumulative counters and last-action snapshot."""

    left_clicks: int = 0
    right_clicks: int = 0
    double_clicks: int = 0
    scroll_actions: int = 0
    drag_operations: int = 0
    is_dragging: bool = False
    last_action: MouseActionType = MouseActionType.NONE
    last_action_timestamp: float = 0.0

    @property
    def total_clicks(self) -> int:
        """Return sum of all click actions."""
        return self.left_clicks + self.right_clicks + self.double_clicks


class MouseActionExecutor:
    """Thread-safe mouse action dispatcher with cooldowns and button-release safety."""

    def __init__(
        self,
        gesture_config: Optional[GestureConfig] = None,
        backend: Optional[MouseBackend] = None,
        enable_pyautogui_failsafe: bool = True,
        dry_run: bool = False,
    ) -> None:
        self._config = gesture_config or GestureConfig()
        self._config.validate()
        self._backend: MouseBackend = backend or PyAutoGUIMouseBackend(
            enable_failsafe=enable_pyautogui_failsafe
        )
        self._dry_run = bool(dry_run)
        self._lock = threading.RLock()

        self._left_clicks = 0
        self._right_clicks = 0
        self._double_clicks = 0
        self._scroll_actions = 0
        self._drag_operations = 0
        self._is_left_button_down = False
        self._last_action = MouseActionType.NONE
        self._last_action_ts = 0.0
        self._last_left_click_ts = 0.0
        self._last_right_click_ts = 0.0
        self._last_double_click_ts = 0.0
        self._scroll_accumulator = 0.0

    @property
    def dry_run(self) -> bool:
        """Return True when actions are simulated without sending OS mouse events."""
        return self._dry_run

    def set_dry_run(self, dry_run: bool) -> None:
        """Toggle dry-run mode safely, releasing any held button first."""
        with self._lock:
            if dry_run and self._is_left_button_down:
                self.release_all_buttons()
            self._dry_run = bool(dry_run)

    def update_config(self, gesture_config: GestureConfig) -> None:
        """Apply updated cooldown and threshold parameters."""
        gesture_config.validate()
        with self._lock:
            self._config = gesture_config

    @property
    def stats(self) -> MouseActionStats:
        """Return a thread-safe snapshot of execution counts."""
        with self._lock:
            return MouseActionStats(
                left_clicks=self._left_clicks,
                right_clicks=self._right_clicks,
                double_clicks=self._double_clicks,
                scroll_actions=self._scroll_actions,
                drag_operations=self._drag_operations,
                is_dragging=self._is_left_button_down,
                last_action=self._last_action,
                last_action_timestamp=self._last_action_ts,
            )

    def left_click(self, now: Optional[float] = None) -> bool:
        """Trigger a debounced single left click if cooldown has elapsed."""
        ts = now if now is not None else time.monotonic()
        with self._lock:
            if ts - self._last_left_click_ts < self._config.click_cooldown_sec:
                return False
            if self._is_left_button_down:
                return False

            self._dispatch_backend(lambda: self._backend.click("left"), "left_click")
            self._left_clicks += 1
            self._last_left_click_ts = ts
            self._last_action = MouseActionType.LEFT_CLICK
            self._last_action_ts = ts
            return True

    def right_click(self, now: Optional[float] = None) -> bool:
        """Trigger a debounced single right click if cooldown has elapsed."""
        ts = now if now is not None else time.monotonic()
        with self._lock:
            if ts - self._last_right_click_ts < self._config.click_cooldown_sec:
                return False
            if self._is_left_button_down:
                return False

            self._dispatch_backend(lambda: self._backend.click("right"), "right_click")
            self._right_clicks += 1
            self._last_right_click_ts = ts
            self._last_action = MouseActionType.RIGHT_CLICK
            self._last_action_ts = ts
            return True

    def double_click(self, now: Optional[float] = None) -> bool:
        """Trigger a debounced left double-click if cooldown has elapsed."""
        ts = now if now is not None else time.monotonic()
        with self._lock:
            if ts - self._last_double_click_ts < self._config.double_click_cooldown_sec:
                return False
            if self._is_left_button_down:
                return False

            self._dispatch_backend(lambda: self._backend.double_click("left"), "double_click")
            self._double_clicks += 1
            self._last_double_click_ts = ts
            # Suppress immediate single click right after double click
            self._last_left_click_ts = ts
            self._last_action = MouseActionType.DOUBLE_CLICK
            self._last_action_ts = ts
            return True

    def start_drag(self, now: Optional[float] = None) -> bool:
        """Press and hold the left mouse button to begin a drag-and-drop operation."""
        ts = now if now is not None else time.monotonic()
        with self._lock:
            if self._is_left_button_down:
                return False
            self._dispatch_backend(lambda: self._backend.mouse_down("left"), "start_drag")
            self._is_left_button_down = True
            self._drag_operations += 1
            self._last_action = MouseActionType.DRAG_START
            self._last_action_ts = ts
            return True

    def end_drag(self, now: Optional[float] = None) -> bool:
        """Release the held left mouse button to complete a drag-and-drop operation."""
        ts = now if now is not None else time.monotonic()
        with self._lock:
            if not self._is_left_button_down:
                return False
            try:
                self._dispatch_backend(lambda: self._backend.mouse_up("left"), "end_drag")
            finally:
                self._is_left_button_down = False
                self._last_action = MouseActionType.DRAG_END
                self._last_action_ts = ts
            return True

    def scroll(self, delta: float, now: Optional[float] = None) -> int:
        """Accumulate fractional scroll deltas and emit integer wheel scroll steps."""
        ts = now if now is not None else time.monotonic()
        with self._lock:
            if self._is_left_button_down:
                return 0
            self._scroll_accumulator += float(delta)
            # Clamp magnitude per tick to keep scrolling smooth and predictable
            clicks = int(self._scroll_accumulator)
            if clicks == 0:
                return 0
            self._scroll_accumulator -= clicks
            clamped_clicks = max(-15, min(15, clicks))
            self._dispatch_backend(
                lambda: self._backend.scroll(clamped_clicks),
                "scroll",
            )
            self._scroll_actions += 1
            self._last_action = (
                MouseActionType.SCROLL_UP if clamped_clicks > 0 else MouseActionType.SCROLL_DOWN
            )
            self._last_action_ts = ts
            return clamped_clicks

    def reset_scroll_accumulator(self) -> None:
        """Clear any residual fractional scroll delta when exiting scroll mode."""
        with self._lock:
            self._scroll_accumulator = 0.0

    def release_all_buttons(self) -> bool:
        """Ensure any held mouse buttons are released immediately."""
        with self._lock:
            if not self._is_left_button_down:
                return False
            try:
                if not self._dry_run:
                    self._backend.mouse_up("left")
            except pyautogui.FailSafeException:
                logger.warning("PyAutoGUI failsafe raised during release_all_buttons.")
                self._is_left_button_down = False
                raise
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed releasing left mouse button: %s", exc)
            finally:
                self._is_left_button_down = False
                self._last_action = MouseActionType.RELEASE_ALL
                self._last_action_ts = time.monotonic()
            return True

    def reset_counters(self) -> None:
        """Reset action telemetry counters (after releasing held buttons)."""
        with self._lock:
            self.release_all_buttons()
            self._left_clicks = 0
            self._right_clicks = 0
            self._double_clicks = 0
            self._scroll_actions = 0
            self._drag_operations = 0
            self._scroll_accumulator = 0.0
            self._last_action = MouseActionType.NONE

    def _dispatch_backend(self, fn: Callable[[], None], label: str) -> None:
        """Execute backend callable when not in dry-run, handling PyAutoGUI errors."""
        if self._dry_run:
            return
        try:
            fn()
        except pyautogui.FailSafeException:
            logger.warning("PyAutoGUI fail-safe triggered during %s.", label)
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("Mouse action '%s' failed: %s", label, exc)
            raise RuntimeError(f"Mouse action '{label}' failed: {exc}") from exc
