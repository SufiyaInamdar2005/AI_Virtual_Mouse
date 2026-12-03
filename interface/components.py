"""Reusable dark-themed CustomTkinter UI primitives for AI Virtual Mouse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import customtkinter as ctk


@dataclass(frozen=True)
class ThemePalette:
    """Commercial dark-theme color tokens."""

    bg_app: str = "#0B0F17"
    bg_sidebar: str = "#111622"
    bg_card: str = "#161D2C"
    bg_card_alt: str = "#1C2538"
    border: str = "#26324A"
    text_primary: str = "#F0F6FC"
    text_muted: str = "#94A3B8"
    accent_cyan: str = "#00D4FF"
    accent_cyan_hover: str = "#00B4DB"
    success: str = "#10B981"
    warning: str = "#F59E0B"
    danger: str = "#EF4444"
    danger_hover: str = "#DC2626"


PALETTE = ThemePalette()


class StatCard(ctk.CTkFrame):
    """Compact telemetry card displaying a metric title, large value, and sub-label."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        title: str,
        initial_value: str = "-",
        subtitle: str = "",
        accent_color: str = PALETTE.accent_cyan,
    ) -> None:
        super().__init__(
            master,
            fg_color=PALETTE.bg_card,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=12,
        )
        self.grid_columnconfigure(0, weight=1)

        self._title_lbl = ctk.CTkLabel(
            self,
            text=title.upper(),
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=PALETTE.text_muted,
            anchor="w",
        )
        self._title_lbl.grid(row=0, column=0, padx=14, pady=(10, 2), sticky="ew")

        self._value_lbl = ctk.CTkLabel(
            self,
            text=initial_value,
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=accent_color,
            anchor="w",
        )
        self._value_lbl.grid(row=1, column=0, padx=14, pady=(0, 2), sticky="ew")

        self._sub_lbl = ctk.CTkLabel(
            self,
            text=subtitle,
            font=ctk.CTkFont(size=11),
            text_color=PALETTE.text_muted,
            anchor="w",
        )
        self._sub_lbl.grid(row=2, column=0, padx=14, pady=(0, 10), sticky="ew")

    def set_value(self, value: str, subtitle: str | None = None, color: str | None = None) -> None:
        """Update card text and optional accent color."""
        self._value_lbl.configure(text=value)
        if color is not None:
            self._value_lbl.configure(text_color=color)
        if subtitle is not None:
            self._sub_lbl.configure(text=subtitle)


class StatusPill(ctk.CTkFrame):
    """Rounded status badge showing system/camera/control state."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        label: str,
        value: str = "OFFLINE",
        pill_color: str = PALETTE.text_muted,
    ) -> None:
        super().__init__(
            master,
            fg_color=PALETTE.bg_card_alt,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=16,
        )
        self._label = ctk.CTkLabel(
            self,
            text=f"{label}:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=PALETTE.text_muted,
        )
        self._label.pack(side="left", padx=(10, 4), pady=5)

        self._value = ctk.CTkLabel(
            self,
            text=value,
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=pill_color,
        )
        self._value.pack(side="left", padx=(0, 10), pady=5)

    def set_status(self, value: str, color: str) -> None:
        """Update pill text and color."""
        self._value.configure(text=value, text_color=color)


class SliderSettingRow(ctk.CTkFrame):
    """Labeled slider row with live formatted numeric readout."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        title: str,
        description: str,
        min_val: float,
        max_val: float,
        initial_val: float,
        step_format: str = "{:.2f}",
        number_of_steps: int | None = None,
        on_change: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__(
            master,
            fg_color=PALETTE.bg_card,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=10,
        )
        self._step_format = step_format
        self._on_change = on_change
        self.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, padx=14, pady=(10, 2), sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header,
            text=title,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=PALETTE.text_primary,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self._val_lbl = ctk.CTkLabel(
            header,
            text=step_format.format(initial_val),
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=PALETTE.accent_cyan,
            anchor="e",
        )
        self._val_lbl.grid(row=0, column=1, sticky="e")

        ctk.CTkLabel(
            self,
            text=description,
            font=ctk.CTkFont(size=11),
            text_color=PALETTE.text_muted,
            anchor="w",
        ).grid(row=1, column=0, padx=14, pady=(0, 4), sticky="ew")

        slider_kwargs: dict = {
            "from_": min_val,
            "to": max_val,
            "command": self._handle_slide,
            "progress_color": PALETTE.accent_cyan,
            "button_color": PALETTE.accent_cyan,
            "button_hover_color": PALETTE.accent_cyan_hover,
        }
        if number_of_steps is not None:
            slider_kwargs["number_of_steps"] = number_of_steps

        self._slider = ctk.CTkSlider(self, **slider_kwargs)
        self._slider.set(initial_val)
        self._slider.grid(row=2, column=0, padx=14, pady=(4, 12), sticky="ew")

    def _handle_slide(self, value: float) -> None:
        self._val_lbl.configure(text=self._step_format.format(value))
        if self._on_change is not None:
            self._on_change(float(value))

    def set_value(self, value: float) -> None:
        """Programmatically update slider value and readout."""
        self._slider.set(value)
        self._val_lbl.configure(text=self._step_format.format(value))

    def get_value(self) -> float:
        """Return current slider value."""
        return float(self._slider.get())


class ToggleSettingRow(ctk.CTkFrame):
    """Labeled boolean switch row."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        title: str,
        description: str,
        initial: bool,
        on_toggle: Callable[[bool], None] | None = None,
    ) -> None:
        super().__init__(
            master,
            fg_color=PALETTE.bg_card,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=10,
        )
        self._on_toggle = on_toggle
        self._var = ctk.BooleanVar(value=bool(initial))
        self.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self,
            text=title,
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=PALETTE.text_primary,
            anchor="w",
        ).grid(row=0, column=0, padx=14, pady=(10, 2), sticky="w")

        ctk.CTkLabel(
            self,
            text=description,
            font=ctk.CTkFont(size=11),
            text_color=PALETTE.text_muted,
            anchor="w",
        ).grid(row=1, column=0, padx=14, pady=(0, 10), sticky="w")

        self._switch = ctk.CTkSwitch(
            self,
            text="",
            variable=self._var,
            command=self._handle_toggle,
            progress_color=PALETTE.accent_cyan,
        )
        self._switch.grid(row=0, column=1, rowspan=2, padx=14, pady=10, sticky="e")

    def _handle_toggle(self) -> None:
        if self._on_toggle is not None:
            self._on_toggle(bool(self._var.get()))

    def set_value(self, enabled: bool) -> None:
        """Programmatically set switch state."""
        self._var.set(bool(enabled))


class GestureGuideCard(ctk.CTkFrame):
    """Card documenting a hand gesture, trigger rule, and desktop action."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        gesture_name: str,
        posture_summary: str,
        action_summary: str,
        badge_color: str = PALETTE.accent_cyan,
    ) -> None:
        super().__init__(
            master,
            fg_color=PALETTE.bg_card,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=10,
        )
        self.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self,
            text=gesture_name,
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=badge_color,
            anchor="w",
        ).grid(row=0, column=0, padx=14, pady=(12, 2), sticky="ew")

        ctk.CTkLabel(
            self,
            text=f"Posture: {posture_summary}",
            font=ctk.CTkFont(size=12),
            text_color=PALETTE.text_primary,
            anchor="w",
            wraplength=420,
            justify="left",
        ).grid(row=1, column=0, padx=14, pady=2, sticky="ew")

        ctk.CTkLabel(
            self,
            text=f"Action: {action_summary}",
            font=ctk.CTkFont(size=12),
            text_color=PALETTE.text_muted,
            anchor="w",
            wraplength=420,
            justify="left",
        ).grid(row=2, column=0, padx=14, pady=(2, 12), sticky="ew")


class SectionHeader(ctk.CTkFrame):
    """Consistent screen header with title and subtitle."""

    def __init__(self, master: ctk.CTkBaseClass, title: str, subtitle: str) -> None:
        super().__init__(master, fg_color="transparent")
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            self,
            text=title,
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=PALETTE.text_primary,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            self,
            text=subtitle,
            font=ctk.CTkFont(size=12),
            text_color=PALETTE.text_muted,
            anchor="w",
        ).grid(row=1, column=0, pady=(2, 0), sticky="w")
