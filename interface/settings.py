"""Gesture Controls and Mouse Settings screens for CustomTkinter."""

from __future__ import annotations

from typing import Callable, List

import customtkinter as ctk

from config import AppConfig
from interface.components import (
    PALETTE,
    GestureGuideCard,
    SectionHeader,
    SliderSettingRow,
    ToggleSettingRow,
)


class GestureControlsScreen(ctk.CTkScrollableFrame):
    """Screen 3: Gesture reference guide and normalized threshold tuning."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        config: AppConfig,
        on_config_changed: Callable[[AppConfig], None],
        on_save: Callable[[], None],
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._config = config
        self._on_changed = on_config_changed
        self._on_save = on_save
        self.grid_columnconfigure((0, 1), weight=1)

        SectionHeader(
            self,
            "Gesture Controls & Thresholds",
            "Review active hand postures and fine-tune normalized thresholds, delays, and cooldowns",
        ).grid(row=0, column=0, columnspan=2, padx=6, pady=(0, 12), sticky="ew")

        guides = [
            ("MOVE CURSOR", "Index finger extended (middle, ring, pinky curled)", "Smoothly moves desktop cursor using One Euro Filter.", PALETTE.accent_cyan),
            ("LEFT CLICK / DRAG", "Thumb tip (4) + Index tip (8) pinch", "Quick tap triggers Left Click; hold > Drag Delay drags until release.", PALETTE.success),
            ("RIGHT CLICK", "Thumb tip (4) + Middle tip (12) pinch (index extended)", "Triggers one Right Click per pinch gesture.", "#A78BFA"),
            ("DOUBLE CLICK", "Thumb (4) + Index (8) + Middle (12) triple pinch", "Triggers a dedicated Double Click without colliding with single click.", "#38BDF8"),
            ("SCROLL UP / DOWN", "Index (8) + Middle (12) extended together", "Move two fingers vertically upward or downward for smooth scrolling.", "#34D399"),
            ("PAUSE / RESUME", "Closed fist (all fingers curled) held steadily", "Freezes cursor & mouse actions; repeat hold or use UI button to resume.", PALETTE.warning),
        ]
        for idx, (name, posture, action, color) in enumerate(guides):
            card = GestureGuideCard(self, name, posture, action, badge_color=color)
            card.grid(row=1 + idx // 2, column=idx % 2, padx=6, pady=6, sticky="nsew")

        sliders_title = ctk.CTkLabel(
            self,
            text="Threshold & Timing Tuning",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=PALETTE.text_primary,
            anchor="w",
        )
        sliders_title.grid(row=4, column=0, columnspan=2, padx=6, pady=(14, 6), sticky="w")

        g = self._config.gesture
        self._pinch_slider = SliderSettingRow(
            self,
            "Left Pinch Threshold (Normalized)",
            "Maximum thumb-index distance relative to palm size to trigger left click/drag.",
            0.12, 0.55, g.pinch_threshold_norm,
            on_change=lambda v: self._update_gesture("pinch_threshold_norm", v),
        )
        self._pinch_slider.grid(row=5, column=0, padx=6, pady=6, sticky="ew")

        self._right_slider = SliderSettingRow(
            self,
            "Right-Click Pinch Threshold",
            "Maximum thumb-middle normalized distance for right click.",
            0.12, 0.55, g.right_click_threshold_norm,
            on_change=lambda v: self._update_gesture("right_click_threshold_norm", v),
        )
        self._right_slider.grid(row=5, column=1, padx=6, pady=6, sticky="ew")

        self._double_slider = SliderSettingRow(
            self,
            "Double-Click Triple Pinch Threshold",
            "Maximum spread across thumb, index, and middle tips for double click.",
            0.15, 0.60, g.double_click_threshold_norm,
            on_change=lambda v: self._update_gesture("double_click_threshold_norm", v),
        )
        self._double_slider.grid(row=6, column=0, padx=6, pady=6, sticky="ew")

        self._scroll_slider = SliderSettingRow(
            self,
            "Scroll Speed Multiplier",
            "Vertical wheel sensitivity during two-finger scroll movement.",
            10.0, 150.0, g.scroll_sensitivity, step_format="{:.0f}",
            on_change=lambda v: self._update_gesture("scroll_sensitivity", v),
        )
        self._scroll_slider.grid(row=6, column=1, padx=6, pady=6, sticky="ew")

        self._delay_slider = SliderSettingRow(
            self,
            "Gesture Activation Delay (s)",
            "Minimum hold duration to filter out fleeting transitional frames.",
            0.0, 0.30, g.activation_delay_sec,
            on_change=lambda v: self._update_gesture("activation_delay_sec", v),
        )
        self._delay_slider.grid(row=7, column=0, padx=6, pady=6, sticky="ew")

        self._cooldown_slider = SliderSettingRow(
            self,
            "Click Cooldown Interval (s)",
            "Minimum pause between consecutive left or right click triggers.",
            0.10, 1.20, g.click_cooldown_sec,
            on_change=lambda v: self._update_gesture("click_cooldown_sec", v),
        )
        self._cooldown_slider.grid(row=7, column=1, padx=6, pady=6, sticky="ew")

        ctk.CTkButton(
            self,
            text="Save Gesture Settings",
            command=self._on_save,
            fg_color=PALETTE.accent_cyan,
            hover_color=PALETTE.accent_cyan_hover,
            text_color="#071018",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=38,
        ).grid(row=8, column=0, columnspan=2, padx=6, pady=14, sticky="e")

    def _update_gesture(self, field_name: str, value: float) -> None:
        setattr(self._config.gesture, field_name, float(value))
        self._config.gesture.validate()
        self._on_changed(self._config)

    def sync_from_config(self, config: AppConfig) -> None:
        """Refresh UI widgets after reset or external config update."""
        self._config = config
        g = config.gesture
        self._pinch_slider.set_value(g.pinch_threshold_norm)
        self._right_slider.set_value(g.right_click_threshold_norm)
        self._double_slider.set_value(g.double_click_threshold_norm)
        self._scroll_slider.set_value(g.scroll_sensitivity)
        self._delay_slider.set_value(g.activation_delay_sec)
        self._cooldown_slider.set_value(g.click_cooldown_sec)


class MouseSettingsScreen(ctk.CTkScrollableFrame):
    """Screen 4: Webcam, sensitivity, smoothing filter, confidence, and safety settings."""

    RESOLUTIONS: List[str] = ["640x480", "1280x720", "1920x1080"]
    SMOOTHING_MODES: List[str] = ["one_euro", "exponential", "moving_average"]

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        config: AppConfig,
        available_cameras: List[int],
        on_config_changed: Callable[[AppConfig], None],
        on_save: Callable[[], None],
        on_reset: Callable[[], None],
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._config = config
        self._on_changed = on_config_changed
        self._on_save = on_save
        self._on_reset = on_reset
        self.grid_columnconfigure((0, 1), weight=1)

        SectionHeader(
            self,
            "Mouse & Camera Settings",
            "Configure webcam device, resolution, cursor sensitivity, smoothing filter, and safety guards",
        ).grid(row=0, column=0, columnspan=2, padx=6, pady=(0, 12), sticky="ew")

        # Camera & Filter selectors
        select_card = ctk.CTkFrame(
            self,
            fg_color=PALETTE.bg_card,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=10,
        )
        select_card.grid(row=1, column=0, columnspan=2, padx=6, pady=6, sticky="ew")
        select_card.grid_columnconfigure((0, 1, 2), weight=1)

        cam_choices = [f"Camera {idx}" for idx in (available_cameras or [0])]
        cur_cam_label = f"Camera {config.camera.camera_index}"
        if cur_cam_label not in cam_choices:
            cam_choices.append(cur_cam_label)

        ctk.CTkLabel(select_card, text="Webcam Device", font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=0, column=0, padx=14, pady=(10, 4), sticky="w"
        )
        self._cam_menu = ctk.CTkOptionMenu(
            select_card,
            values=cam_choices,
            command=self._on_camera_selected,
            fg_color=PALETTE.bg_card_alt,
            button_color=PALETTE.accent_cyan,
            text_color=PALETTE.text_primary,
        )
        self._cam_menu.set(cur_cam_label)
        self._cam_menu.grid(row=1, column=0, padx=14, pady=(0, 12), sticky="ew")

        cur_res = f"{config.camera.frame_width}x{config.camera.frame_height}"
        res_choices = list(self.RESOLUTIONS)
        if cur_res not in res_choices:
            res_choices.append(cur_res)

        ctk.CTkLabel(select_card, text="Camera Resolution", font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=0, column=1, padx=14, pady=(10, 4), sticky="w"
        )
        self._res_menu = ctk.CTkOptionMenu(
            select_card,
            values=res_choices,
            command=self._on_resolution_selected,
            fg_color=PALETTE.bg_card_alt,
            button_color=PALETTE.accent_cyan,
            text_color=PALETTE.text_primary,
        )
        self._res_menu.set(cur_res)
        self._res_menu.grid(row=1, column=1, padx=14, pady=(0, 12), sticky="ew")

        ctk.CTkLabel(select_card, text="Smoothing Filter", font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=0, column=2, padx=14, pady=(10, 4), sticky="w"
        )
        self._smooth_menu = ctk.CTkOptionMenu(
            select_card,
            values=self.SMOOTHING_MODES,
            command=self._on_smoothing_mode_selected,
            fg_color=PALETTE.bg_card_alt,
            button_color=PALETTE.accent_cyan,
            text_color=PALETTE.text_primary,
        )
        self._smooth_menu.set(config.cursor.smoothing_mode)
        self._smooth_menu.grid(row=1, column=2, padx=14, pady=(0, 12), sticky="ew")

        # Sliders
        self._sens_slider = SliderSettingRow(
            self,
            "Cursor Sensitivity",
            "Scales hand-to-screen travel inside the active control zone.",
            0.4, 3.0, config.cursor.sensitivity,
            on_change=lambda v: self._update_cursor("sensitivity", v),
        )
        self._sens_slider.grid(row=2, column=0, padx=6, pady=6, sticky="ew")

        self._smooth_slider = SliderSettingRow(
            self,
            "Smoothing Factor (EMA / Responsiveness)",
            "Lower values smooth more aggressively; higher values respond faster.",
            0.05, 0.95, config.cursor.smoothing_factor,
            on_change=lambda v: self._update_cursor("smoothing_factor", v),
        )
        self._smooth_slider.grid(row=2, column=1, padx=6, pady=6, sticky="ew")

        self._deadzone_slider = SliderSettingRow(
            self,
            "Dead-Zone Radius (px)",
            "Ignores sub-threshold micro-tremors when holding the cursor still.",
            0.0, 12.0, config.cursor.dead_zone_px, step_format="{:.1f}",
            on_change=lambda v: self._update_cursor("dead_zone_px", v),
        )
        self._deadzone_slider.grid(row=3, column=0, padx=6, pady=6, sticky="ew")

        self._conf_slider = SliderSettingRow(
            self,
            "Hand Tracking Confidence",
            "Minimum MediaPipe detection & tracking confidence required.",
            0.25, 0.95, config.hand_tracking.min_hand_detection_confidence,
            on_change=self._on_confidence_changed,
        )
        self._conf_slider.grid(row=3, column=1, padx=6, pady=6, sticky="ew")

        # Toggles
        self._flip_toggle = ToggleSettingRow(
            self,
            "Mirror Webcam Feed",
            "Flip horizontally so hand movement matches screen direction naturally.",
            config.camera.flip_horizontal,
            on_toggle=lambda v: self._update_camera_bool("flip_horizontal", v),
        )
        self._flip_toggle.grid(row=4, column=0, padx=6, pady=6, sticky="ew")

        self._roi_toggle = ToggleSettingRow(
            self,
            "Display Active Control Zone",
            "Draw the cyan ROI mapping rectangle over the live webcam feed.",
            config.ui.show_roi_overlay,
            on_toggle=lambda v: self._update_ui_bool("show_roi_overlay", v),
        )
        self._roi_toggle.grid(row=4, column=1, padx=6, pady=6, sticky="ew")

        self._landmarks_toggle = ToggleSettingRow(
            self,
            "Draw 21 Landmarks & Skeleton",
            "Render finger bones and fingertip halos on the preview image.",
            config.hand_tracking.draw_landmarks,
            on_toggle=self._on_draw_toggle,
        )
        self._landmarks_toggle.grid(row=5, column=0, padx=6, pady=6, sticky="ew")

        self._failsafe_toggle = ToggleSettingRow(
            self,
            "PyAutoGUI Corner Fail-Safe",
            "Halt virtual control immediately if the cursor reaches screen corner (0, 0).",
            config.safety.enable_pyautogui_failsafe,
            on_toggle=lambda v: self._update_safety_bool("enable_pyautogui_failsafe", v),
        )
        self._failsafe_toggle.grid(row=5, column=1, padx=6, pady=6, sticky="ew")

        self._multimon_toggle = ToggleSettingRow(
            self,
            "Multi-Monitor Virtual Desktop",
            "Span cursor mapping across all connected monitors instead of primary screen only.",
            config.cursor.multi_monitor,
            on_toggle=lambda v: self._update_cursor_bool("multi_monitor", v),
        )
        self._multimon_toggle.grid(row=6, column=0, columnspan=2, padx=6, pady=6, sticky="ew")

        btn_bar = ctk.CTkFrame(self, fg_color="transparent")
        btn_bar.grid(row=7, column=0, columnspan=2, padx=6, pady=14, sticky="e")

        ctk.CTkButton(
            btn_bar,
            text="Reset to Defaults",
            command=self._on_reset,
            fg_color=PALETTE.bg_card_alt,
            hover_color="#2A3650",
            text_color=PALETTE.text_primary,
            height=38,
        ).pack(side="left", padx=(0, 10))

        ctk.CTkButton(
            btn_bar,
            text="Save Preferences",
            command=self._on_save,
            fg_color=PALETTE.accent_cyan,
            hover_color=PALETTE.accent_cyan_hover,
            text_color="#071018",
            font=ctk.CTkFont(size=13, weight="bold"),
            height=38,
        ).pack(side="left")

    def _on_camera_selected(self, label: str) -> None:
        idx = int(label.replace("Camera", "").strip())
        self._config.camera.camera_index = idx
        self._config.camera.validate()
        self._on_changed(self._config)

    def _on_resolution_selected(self, res_text: str) -> None:
        w_str, h_str = res_text.split("x")
        self._config.camera.frame_width = int(w_str)
        self._config.camera.frame_height = int(h_str)
        self._config.camera.validate()
        self._on_changed(self._config)

    def _on_smoothing_mode_selected(self, mode: str) -> None:
        self._config.cursor.smoothing_mode = mode
        self._config.cursor.validate()
        self._on_changed(self._config)

    def _update_cursor(self, field_name: str, value: float) -> None:
        setattr(self._config.cursor, field_name, float(value))
        self._config.cursor.validate()
        self._on_changed(self._config)

    def _on_confidence_changed(self, value: float) -> None:
        self._config.hand_tracking.min_hand_detection_confidence = float(value)
        self._config.hand_tracking.min_tracking_confidence = float(value)
        self._config.hand_tracking.validate()
        self._on_changed(self._config)

    def _update_camera_bool(self, field_name: str, value: bool) -> None:
        setattr(self._config.camera, field_name, bool(value))
        self._on_changed(self._config)

    def _update_ui_bool(self, field_name: str, value: bool) -> None:
        setattr(self._config.ui, field_name, bool(value))
        self._on_changed(self._config)

    def _on_draw_toggle(self, value: bool) -> None:
        self._config.hand_tracking.draw_landmarks = bool(value)
        self._config.hand_tracking.draw_connections = bool(value)
        self._on_changed(self._config)

    def _update_safety_bool(self, field_name: str, value: bool) -> None:
        setattr(self._config.safety, field_name, bool(value))
        self._on_changed(self._config)

    def _update_cursor_bool(self, field_name: str, value: bool) -> None:
        setattr(self._config.cursor, field_name, bool(value))
        self._config.cursor.validate()
        self._on_changed(self._config)

    def sync_from_config(self, config: AppConfig) -> None:
        """Sync UI controls after reset or external changes."""
        self._config = config
        self._cam_menu.set(f"Camera {config.camera.camera_index}")
        self._res_menu.set(f"{config.camera.frame_width}x{config.camera.frame_height}")
        self._smooth_menu.set(config.cursor.smoothing_mode)
        self._sens_slider.set_value(config.cursor.sensitivity)
        self._smooth_slider.set_value(config.cursor.smoothing_factor)
        self._deadzone_slider.set_value(config.cursor.dead_zone_px)
        self._conf_slider.set_value(config.hand_tracking.min_hand_detection_confidence)
        self._flip_toggle.set_value(config.camera.flip_horizontal)
        self._roi_toggle.set_value(config.ui.show_roi_overlay)
        self._landmarks_toggle.set_value(config.hand_tracking.draw_landmarks)
        self._failsafe_toggle.set_value(config.safety.enable_pyautogui_failsafe)
        self._multimon_toggle.set_value(config.cursor.multi_monitor)
