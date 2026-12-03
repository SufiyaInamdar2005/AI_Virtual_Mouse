"""Main CustomTkinter dark-themed desktop application for AI Virtual Mouse."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from config import DEFAULT_CONFIG_PATH, LOGS_DIR, AppConfig, reset_to_defaults, save_config
from interface.components import (
    PALETTE,
    SectionHeader,
    SliderSettingRow,
    StatCard,
    StatusPill,
)
from interface.live_tracking import (
    LiveTrackingScreen,
    PipelineTelemetry,
    VideoPreviewPanel,
    VirtualMousePipeline,
)
from interface.settings import GestureControlsScreen, MouseSettingsScreen
from modules.camera_manager import list_available_cameras
from modules.performance_monitor import PerformanceMonitor

logger = logging.getLogger(__name__)


class HomeDashboardScreen(ctk.CTkScrollableFrame):
    """Screen 1: Primary command center with live preview, KPIs, and quick controls."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        config: AppConfig,
        available_cameras: List[int],
        on_start: Callable[[], None],
        on_stop: Callable[[], None],
        on_pause: Callable[[], None],
        on_resume: Callable[[], None],
        on_quick_config: Callable[[AppConfig], None],
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._config = config
        self._on_quick_config = on_quick_config
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)

        SectionHeader(
            self,
            "Home Dashboard",
            "Real-time hand tracking preview, virtual cursor telemetry, and instant controls",
        ).grid(row=0, column=0, columnspan=2, padx=6, pady=(0, 10), sticky="ew")

        # Left column: Live webcam preview + action buttons
        left_col = ctk.CTkFrame(self, fg_color="transparent")
        left_col.grid(row=1, column=0, padx=(6, 8), pady=4, sticky="nsew")
        left_col.grid_columnconfigure(0, weight=1)

        self.preview_panel = VideoPreviewPanel(left_col, preview_size=(640, 360))
        self.preview_panel.grid(row=0, column=0, sticky="nsew")

        btn_bar = ctk.CTkFrame(
            left_col,
            fg_color=PALETTE.bg_card,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=12,
        )
        btn_bar.grid(row=1, column=0, pady=(10, 0), sticky="ew")
        btn_bar.grid_columnconfigure((0, 1, 2, 3), weight=1)

        ctk.CTkButton(
            btn_bar,
            text="Start Virtual Mouse",
            command=on_start,
            fg_color=PALETTE.success,
            hover_color="#059669",
            text_color="#05130D",
            font=ctk.CTkFont(size=12, weight="bold"),
            height=38,
        ).grid(row=0, column=0, padx=(10, 5), pady=10, sticky="ew")

        ctk.CTkButton(
            btn_bar,
            text="Stop Virtual Mouse",
            command=on_stop,
            fg_color=PALETTE.bg_card_alt,
            hover_color="#2B3650",
            text_color=PALETTE.text_primary,
            font=ctk.CTkFont(size=12, weight="bold"),
            height=38,
        ).grid(row=0, column=1, padx=5, pady=10, sticky="ew")

        ctk.CTkButton(
            btn_bar,
            text="Pause Controls",
            command=on_pause,
            fg_color=PALETTE.warning,
            hover_color="#D97706",
            text_color="#1A1204",
            font=ctk.CTkFont(size=12, weight="bold"),
            height=38,
        ).grid(row=0, column=2, padx=5, pady=10, sticky="ew")

        ctk.CTkButton(
            btn_bar,
            text="Resume Controls",
            command=on_resume,
            fg_color=PALETTE.accent_cyan,
            hover_color=PALETTE.accent_cyan_hover,
            text_color="#06121A",
            font=ctk.CTkFont(size=12, weight="bold"),
            height=38,
        ).grid(row=0, column=3, padx=(5, 10), pady=10, sticky="ew")

        # Right column: Quick tuning controls
        right_col = ctk.CTkFrame(
            self,
            fg_color=PALETTE.bg_card,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=12,
        )
        right_col.grid(row=1, column=1, padx=(8, 6), pady=4, sticky="nsew")
        right_col.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            right_col,
            text="Quick Calibration & Controls",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=PALETTE.text_primary,
            anchor="w",
        ).grid(row=0, column=0, padx=14, pady=(12, 6), sticky="ew")

        cam_choices = [f"Camera {idx}" for idx in (available_cameras or [0])]
        cur_cam = f"Camera {config.camera.camera_index}"
        if cur_cam not in cam_choices:
            cam_choices.append(cur_cam)

        cam_row = ctk.CTkFrame(right_col, fg_color="transparent")
        cam_row.grid(row=1, column=0, padx=14, pady=(4, 8), sticky="ew")
        cam_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            cam_row,
            text="Camera Selection:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=PALETTE.text_muted,
        ).grid(row=0, column=0, padx=(0, 8), sticky="w")

        self._cam_menu = ctk.CTkOptionMenu(
            cam_row,
            values=cam_choices,
            command=self._on_camera_changed,
            fg_color=PALETTE.bg_card_alt,
            button_color=PALETTE.accent_cyan,
        )
        self._cam_menu.set(cur_cam)
        self._cam_menu.grid(row=0, column=1, sticky="ew")

        self._sens_slider = SliderSettingRow(
            right_col,
            "Sensitivity Adjustment",
            "Cursor travel multiplier inside active control zone.",
            0.4, 3.0, config.cursor.sensitivity,
            on_change=lambda v: self._apply_quick("cursor", "sensitivity", v),
        )
        self._sens_slider.grid(row=2, column=0, padx=12, pady=5, sticky="ew")

        self._pinch_slider = SliderSettingRow(
            right_col,
            "Gesture Threshold Adjustment",
            "Normalized thumb-index pinch distance threshold.",
            0.12, 0.55, config.gesture.pinch_threshold_norm,
            on_change=lambda v: self._apply_quick("gesture", "pinch_threshold_norm", v),
        )
        self._pinch_slider.grid(row=3, column=0, padx=12, pady=5, sticky="ew")

        self._smooth_slider = SliderSettingRow(
            right_col,
            "Cursor Smoothing Adjustment",
            "Filter smoothing factor / responsiveness.",
            0.05, 0.95, config.cursor.smoothing_factor,
            on_change=lambda v: self._apply_quick("cursor", "smoothing_factor", v),
        )
        self._smooth_slider.grid(row=4, column=0, padx=12, pady=(5, 12), sticky="ew")

        # Bottom telemetry KPI grid (6 cards)
        kpi_grid = ctk.CTkFrame(self, fg_color="transparent")
        kpi_grid.grid(row=2, column=0, columnspan=2, padx=6, pady=(12, 6), sticky="ew")
        for col in range(3):
            kpi_grid.grid_columnconfigure(col, weight=1)

        self._gesture_card = StatCard(kpi_grid, "Detected Gesture", "NO_HAND", "Confidence: 0%")
        self._gesture_card.grid(row=0, column=0, padx=(0, 6), pady=6, sticky="ew")

        self._cursor_card = StatCard(kpi_grid, "Cursor Movement", "STANDBY", "Position: -")
        self._cursor_card.grid(row=0, column=1, padx=6, pady=6, sticky="ew")

        self._fps_card = StatCard(kpi_grid, "Current FPS", "0.0 FPS", "Latency: 0.0 ms")
        self._fps_card.grid(row=0, column=2, padx=(6, 0), pady=6, sticky="ew")

        self._clicks_card = StatCard(kpi_grid, "Total Clicks", "0", "L: 0 | R: 0 | D: 0", PALETTE.success)
        self._clicks_card.grid(row=1, column=0, padx=(0, 6), pady=6, sticky="ew")

        self._scroll_card = StatCard(kpi_grid, "Total Scroll Actions", "0", "Drags: 0", "#34D399")
        self._scroll_card.grid(row=1, column=1, padx=6, pady=6, sticky="ew")

        self._hand_card = StatCard(kpi_grid, "Active Hand & Camera", "Offline", "Camera disconnected", PALETTE.text_muted)
        self._hand_card.grid(row=1, column=2, padx=(6, 0), pady=6, sticky="ew")

    def _on_camera_changed(self, label: str) -> None:
        idx = int(label.replace("Camera", "").strip())
        self._apply_quick("camera", "camera_index", idx)

    def _apply_quick(self, section: str, attr: str, value: float | int) -> None:
        sec_obj = getattr(self._config, section)
        setattr(sec_obj, attr, value)
        self._config.validate()
        self._on_quick_config(self._config)

    def sync_from_config(self, config: AppConfig) -> None:
        """Keep quick sliders synchronized with Settings screen updates."""
        self._config = config
        self._cam_menu.set(f"Camera {config.camera.camera_index}")
        self._sens_slider.set_value(config.cursor.sensitivity)
        self._pinch_slider.set_value(config.gesture.pinch_threshold_norm)
        self._smooth_slider.set_value(config.cursor.smoothing_factor)

    def refresh(self, telemetry: PipelineTelemetry, pil_image) -> None:
        """Refresh dashboard preview and all KPI cards."""
        offline_msg = (
            f"Camera Error: {telemetry.last_error}"
            if telemetry.last_error and not telemetry.running
            else None
        )
        self.preview_panel.update_frame(pil_image, offline_text=offline_msg)

        self._gesture_card.set_value(
            telemetry.gesture,
            f"Confidence: {telemetry.gesture_confidence:.0%} | {telemetry.fsm_state}",
        )
        pos_str = (
            f"({telemetry.cursor_position[0]}, {telemetry.cursor_position[1]})"
            if telemetry.cursor_position is not None
            else "-"
        )
        cursor_status = (
            "EMERGENCY STOP" if telemetry.emergency_stopped else
            "PAUSED" if telemetry.paused else
            "ACTIVE" if telemetry.control_enabled else
            "STANDBY"
        )
        cursor_color = (
            PALETTE.danger if telemetry.emergency_stopped else
            PALETTE.warning if telemetry.paused else
            PALETTE.success if telemetry.control_enabled else
            PALETTE.text_muted
        )
        self._cursor_card.set_value(cursor_status, f"Position: {pos_str}", color=cursor_color)
        self._fps_card.set_value(
            f"{telemetry.processing_fps:.1f} FPS",
            f"Latency: {telemetry.latency_ms:.1f} ms | Cam: {telemetry.camera_fps:.1f}",
        )
        s = telemetry.stats
        self._clicks_card.set_value(
            str(s.total_clicks),
            f"L: {s.left_clicks} | R: {s.right_clicks} | D: {s.double_clicks}",
        )
        self._scroll_card.set_value(
            str(s.scroll_actions),
            f"Drags: {s.drag_operations} | Last: {s.last_action.value}",
        )
        cam_label = "Connected" if telemetry.camera_connected else "Disconnected"
        hand_label = (
            f"{telemetry.active_hand} ({telemetry.hand_count})"
            if telemetry.hand_count > 0
            else "No Hand"
        )
        self._hand_card.set_value(
            hand_label,
            f"Camera: {cam_label}",
            color=PALETTE.success if telemetry.camera_connected else PALETTE.danger,
        )


class PerformanceMonitorScreen(ctk.CTkFrame):
    """Screen 5: Live Matplotlib FPS & latency graphs, stats, and event log."""

    def __init__(self, master: ctk.CTkBaseClass, monitor: PerformanceMonitor) -> None:
        super().__init__(master, fg_color="transparent")
        self._monitor = monitor
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, padx=6, pady=(0, 8), sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        SectionHeader(
            header,
            "Performance Monitor",
            "Live throughput, processing latency, hand detection rate, and session telemetry",
        ).grid(row=0, column=0, sticky="w")

        btn_frame = ctk.CTkFrame(header, fg_color="transparent")
        btn_frame.grid(row=0, column=1, sticky="e")

        self._export_lbl = ctk.CTkLabel(
            btn_frame, text="", font=ctk.CTkFont(size=11), text_color=PALETTE.success
        )
        self._export_lbl.pack(side="left", padx=8)

        ctk.CTkButton(
            btn_frame,
            text="Reset Stats",
            command=self._on_reset,
            fg_color=PALETTE.bg_card_alt,
            height=34,
        ).pack(side="left", padx=4)

        ctk.CTkButton(
            btn_frame,
            text="Export Report",
            command=self._on_export,
            fg_color=PALETTE.accent_cyan,
            text_color="#06121A",
            font=ctk.CTkFont(size=12, weight="bold"),
            height=34,
        ).pack(side="left", padx=4)

        kpi_row = ctk.CTkFrame(self, fg_color="transparent")
        kpi_row.grid(row=1, column=0, padx=6, pady=6, sticky="ew")
        kpi_row.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self._avg_fps_card = StatCard(kpi_row, "Average FPS", "0.0")
        self._avg_fps_card.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self._p95_lat_card = StatCard(kpi_row, "P95 Latency", "0.0 ms", accent_color="#34D399")
        self._p95_lat_card.grid(row=0, column=1, padx=6, sticky="ew")

        self._det_rate_card = StatCard(kpi_row, "Hand Detection Rate", "0.0%")
        self._det_rate_card.grid(row=0, column=2, padx=6, sticky="ew")

        self._frames_card = StatCard(kpi_row, "Frames Processed", "0")
        self._frames_card.grid(row=0, column=3, padx=(6, 0), sticky="ew")

        chart_wrap = ctk.CTkFrame(
            self,
            fg_color="#11161F",
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=12,
        )
        chart_wrap.grid(row=2, column=0, padx=6, pady=6, sticky="nsew")
        chart_wrap.grid_columnconfigure(0, weight=3)
        chart_wrap.grid_columnconfigure(1, weight=1)
        chart_wrap.grid_rowconfigure(0, weight=1)

        self._figure = Figure(figsize=(7.2, 4.0), dpi=100, facecolor="#11161F")
        self._monitor.build_figure(self._figure)
        self._canvas = FigureCanvasTkAgg(self._figure, master=chart_wrap)
        self._canvas.get_tk_widget().grid(row=0, column=0, padx=8, pady=8, sticky="nsew")

        events_panel = ctk.CTkFrame(chart_wrap, fg_color=PALETTE.bg_card, corner_radius=10)
        events_panel.grid(row=0, column=1, padx=(0, 8), pady=8, sticky="nsew")
        events_panel.grid_rowconfigure(1, weight=1)
        events_panel.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            events_panel,
            text="Recent Gesture Events",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=PALETTE.text_primary,
        ).grid(row=0, column=0, padx=10, pady=(10, 4), sticky="w")

        self._events_box = ctk.CTkTextbox(
            events_panel,
            fg_color="#0D121B",
            text_color=PALETTE.text_muted,
            font=ctk.CTkFont(family="Consolas", size=11),
            activate_scrollbars=True,
        )
        self._events_box.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="nsew")
        self._events_box.configure(state="disabled")

    def _on_reset(self) -> None:
        self._monitor.reset()
        self._export_lbl.configure(text="Counters reset")
        self.refresh(redraw_chart=True)

    def _on_export(self) -> None:
        out_path = LOGS_DIR / "performance_report.json"
        self._monitor.export_report(out_path)
        self._export_lbl.configure(text=f"Saved: {out_path.name}")

    def refresh(self, redraw_chart: bool = True) -> None:
        """Update KPI cards, Matplotlib plots, and event history box."""
        snap = self._monitor.snapshot()
        self._avg_fps_card.set_value(f"{snap.avg_fps:.1f}", f"Current: {snap.current_fps:.1f} FPS")
        self._p95_lat_card.set_value(f"{snap.p95_latency_ms:.1f} ms", f"Avg: {snap.avg_latency_ms:.1f} ms")
        self._det_rate_card.set_value(
            f"{snap.hand_detection_rate_pct:.1f}%",
            f"False/Low-Conf: {snap.false_activation_events}",
        )
        self._frames_card.set_value(str(snap.total_frames), f"Uptime: {snap.uptime_sec:.0f}s")

        if redraw_chart:
            self._monitor.build_figure(self._figure)
            self._canvas.draw_idle()

        events = self._monitor.get_recent_events(limit=15)
        lines = [f"[{t:6.1f}s] {desc}" for t, desc in events] or ["No gesture actions logged yet."]
        self._events_box.configure(state="normal")
        self._events_box.delete("1.0", "end")
        self._events_box.insert("1.0", "\n".join(lines))
        self._events_box.configure(state="disabled")


class InfoDocumentScreen(ctk.CTkScrollableFrame):
    """Reusable structured document screen for Help & Instructions and About Project."""

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        title: str,
        subtitle: str,
        sections: List[tuple[str, str]],
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.grid_columnconfigure(0, weight=1)
        SectionHeader(self, title, subtitle).grid(row=0, column=0, padx=6, pady=(0, 12), sticky="ew")

        for idx, (sec_title, body) in enumerate(sections, start=1):
            card = ctk.CTkFrame(
                self,
                fg_color=PALETTE.bg_card,
                border_color=PALETTE.border,
                border_width=1,
                corner_radius=12,
            )
            card.grid(row=idx, column=0, padx=6, pady=6, sticky="ew")
            card.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(
                card,
                text=sec_title,
                font=ctk.CTkFont(size=15, weight="bold"),
                text_color=PALETTE.accent_cyan,
                anchor="w",
            ).grid(row=0, column=0, padx=16, pady=(12, 4), sticky="ew")
            ctk.CTkLabel(
                card,
                text=body,
                font=ctk.CTkFont(size=12),
                text_color=PALETTE.text_primary,
                anchor="w",
                justify="left",
                wraplength=880,
            ).grid(row=1, column=0, padx=16, pady=(0, 12), sticky="ew")


class VirtualMouseApp(ctk.CTk):
    """Top-level CustomTkinter window hosting all 7 AI Virtual Mouse screens."""

    NAV_ITEMS = [
        ("home", "Home Dashboard"),
        ("tracking", "Live Hand Tracking"),
        ("gestures", "Gesture Controls"),
        ("settings", "Mouse Settings"),
        ("performance", "Performance Monitor"),
        ("help", "Help & Instructions"),
        ("about", "About Project"),
    ]

    def __init__(
        self,
        config: AppConfig,
        config_path: Path = DEFAULT_CONFIG_PATH,
        probe_cameras: bool = True,
    ) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self._config = config
        self._config_path = config_path
        self._available_cameras = list_available_cameras() if probe_cameras else [0]
        self._pipeline = VirtualMousePipeline(config)
        self._current_screen = "home"
        self._refresh_job: Optional[str] = None
        self._chart_tick = 0
        self._is_closing = False

        self.title(config.ui.app_title)
        self.geometry(f"{config.ui.window_width}x{config.ui.window_height}")
        self.minsize(1024, 680)
        self.configure(fg_color=PALETTE.bg_app)
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self._build_sidebar()
        self._build_topbar()
        self._build_screens()
        self.select_screen("home")
        self._schedule_ui_refresh()

    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkFrame(
            self,
            width=230,
            fg_color=PALETTE.bg_sidebar,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=0,
        )
        sidebar.grid(row=0, column=0, rowspan=2, sticky="nsw")
        sidebar.grid_propagate(False)
        sidebar.grid_rowconfigure(len(self.NAV_ITEMS) + 2, weight=1)

        brand = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand.grid(row=0, column=0, padx=16, pady=(20, 16), sticky="ew")
        ctk.CTkLabel(
            brand,
            text="AI VIRTUAL MOUSE",
            font=ctk.CTkFont(size=17, weight="bold"),
            text_color=PALETTE.accent_cyan,
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            brand,
            text="Intelligent Gesture Control",
            font=ctk.CTkFont(size=11),
            text_color=PALETTE.text_muted,
            anchor="w",
        ).pack(anchor="w")

        self._nav_buttons: Dict[str, ctk.CTkButton] = {}
        for idx, (key, label) in enumerate(self.NAV_ITEMS, start=1):
            btn = ctk.CTkButton(
                sidebar,
                text=label,
                command=lambda k=key: self.select_screen(k),
                fg_color="transparent",
                hover_color=PALETTE.bg_card_alt,
                text_color=PALETTE.text_primary,
                anchor="w",
                height=38,
                corner_radius=8,
                font=ctk.CTkFont(size=13, weight="bold"),
            )
            btn.grid(row=idx, column=0, padx=12, pady=3, sticky="ew")
            self._nav_buttons[key] = btn

        footer = ctk.CTkLabel(
            sidebar,
            text=f"Hotkeys:\nStop: {self._config.safety.emergency_stop_hotkey}\nPause: {self._config.safety.pause_toggle_hotkey}",
            font=ctk.CTkFont(size=11),
            text_color=PALETTE.text_muted,
            justify="left",
            anchor="w",
        )
        footer.grid(row=len(self.NAV_ITEMS) + 3, column=0, padx=16, pady=16, sticky="sw")

    def _build_topbar(self) -> None:
        topbar = ctk.CTkFrame(
            self,
            height=60,
            fg_color=PALETTE.bg_sidebar,
            border_color=PALETTE.border,
            border_width=1,
            corner_radius=0,
        )
        topbar.grid(row=0, column=1, sticky="ew")
        topbar.grid_columnconfigure(2, weight=1)

        self._cam_pill = StatusPill(topbar, "Camera", "OFFLINE", PALETTE.text_muted)
        self._cam_pill.grid(row=0, column=0, padx=(16, 8), pady=10)

        self._ctrl_pill = StatusPill(topbar, "Control", "STANDBY", PALETTE.text_muted)
        self._ctrl_pill.grid(row=0, column=1, padx=8, pady=10)

        self._save_toast = ctk.CTkLabel(
            topbar,
            text="",
            font=ctk.CTkFont(size=12),
            text_color=PALETTE.success,
        )
        self._save_toast.grid(row=0, column=2, padx=12, sticky="e")

        ctk.CTkButton(
            topbar,
            text="EMERGENCY STOP",
            command=self.handle_emergency_stop,
            fg_color=PALETTE.danger,
            hover_color=PALETTE.danger_hover,
            text_color="#FFFFFF",
            font=ctk.CTkFont(size=12, weight="bold"),
            width=150,
            height=36,
        ).grid(row=0, column=3, padx=(8, 16), pady=10, sticky="e")

    def _build_screens(self) -> None:
        container = ctk.CTkFrame(self, fg_color="transparent")
        container.grid(row=1, column=1, padx=14, pady=12, sticky="nsew")
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        self._screens: Dict[str, ctk.CTkBaseClass] = {}

        self._home_screen = HomeDashboardScreen(
            container,
            self._config,
            self._available_cameras,
            on_start=self.handle_start,
            on_stop=self.handle_stop,
            on_pause=self.handle_pause,
            on_resume=self.handle_resume,
            on_quick_config=self.handle_config_updated,
        )
        self._screens["home"] = self._home_screen

        self._tracking_screen = LiveTrackingScreen(
            container,
            on_toggle_ids=self._pipeline.set_show_landmark_ids,
            on_toggle_roi=self._on_toggle_roi,
            initial_roi=self._config.ui.show_roi_overlay,
            on_start=self.handle_start,
            on_stop=self.handle_stop,
            on_reset_emergency=self.handle_reset_emergency_stop,
        )
        self._screens["tracking"] = self._tracking_screen

        self._gestures_screen = GestureControlsScreen(
            container,
            self._config,
            on_config_changed=self.handle_config_updated,
            on_save=self.handle_save_config,
        )
        self._screens["gestures"] = self._gestures_screen

        self._settings_screen = MouseSettingsScreen(
            container,
            self._config,
            self._available_cameras,
            on_config_changed=self.handle_config_updated,
            on_save=self.handle_save_config,
            on_reset=self.handle_reset_config,
        )
        self._screens["settings"] = self._settings_screen

        self._perf_screen = PerformanceMonitorScreen(
            container,
            self._pipeline.performance_monitor,
        )
        self._screens["performance"] = self._perf_screen

        self._screens["help"] = InfoDocumentScreen(
            container,
            "Help & Instructions",
            "Setup checklist, optimal lighting guidelines, gesture guide, and safety recovery",
            sections=[
                (
                    "1. Quick Start",
                    "1) Select your webcam in Home Dashboard or Mouse Settings.\n"
                    "2) Click 'Start Virtual Mouse' to initialize the 21-point hand tracker.\n"
                    "3) Keep your hand inside the cyan ACTIVE CONTROL ZONE box about 40–70 cm from the camera.\n"
                    "4) Use Emergency Stop (top-right red button) or Ctrl+Shift+Q at any time to immediately halt control.",
                ),
                (
                    "2. Gesture Cheat Sheet",
                    "• Move Cursor: Extend Index finger only.\n"
                    "• Left Click: Quick Thumb + Index tip pinch and release.\n"
                    "• Drag & Drop: Hold Thumb + Index pinch, move item, then separate fingers to drop.\n"
                    "• Right Click: Pinch Thumb + Middle finger while keeping Index extended.\n"
                    "• Double Click: Bring Thumb + Index + Middle tips together.\n"
                    "• Scroll Up / Down: Extend Index + Middle fingers together and move vertically.\n"
                    "• Pause / Resume: Hold a Closed Fist steadily, or press Ctrl+Shift+P.",
                ),
                (
                    "3. Lighting & Reliability Tips",
                    "• Avoid strong backlighting behind your hand; front/ambient lighting improves landmark stability.\n"
                    "• If cursor feels jittery, lower Smoothing Factor or increase Dead-Zone Radius in Mouse Settings.\n"
                    "• If clicks fire too easily, lower the Pinch Threshold in Gesture Controls.",
                ),
            ],
        )

        self._screens["about"] = InfoDocumentScreen(
            container,
            "About AI Virtual Mouse",
            "Architecture, computer vision pipeline, smoothing filters, and safety engineering",
            sections=[
                (
                    "System Overview",
                    "AI Virtual Mouse is a real-time touchless desktop control system powered by OpenCV, "
                    "MediaPipe Tasks HandLandmarker (21 3D landmarks), NumPy, PyAutoGUI, CustomTkinter, and Matplotlib.",
                ),
                (
                    "Intelligent Signal Processing & FSM",
                    "• Scale-Invariant Normalization: All pinch and spread distances are normalized by palm scale "
                    "so gestures stay accurate at varying distances from the camera.\n"
                    "• Adaptive One Euro Filter: Eliminates stationary hand tremor while maintaining crisp responsiveness during fast pointer sweeps.\n"
                    "• Conflict-Free Finite-State Machine: Separates Move, Tap Click, Hold Drag, Right Click, Double Click, Scroll, Pause, and Emergency Stop.",
                ),
                (
                    "Safety Engineering",
                    "Includes explicit start activation, automatic held-button release on hand disappearance or shutdown, "
                    "PyAutoGUI corner fail-safe protection, and global keyboard emergency stop shortcuts.",
                ),
            ],
        )

        for frame in self._screens.values():
            frame.grid(row=0, column=0, sticky="nsew")

    def select_screen(self, key: str) -> None:
        """Raise the selected screen and highlight its sidebar navigation button."""
        if key not in self._screens:
            return
        self._current_screen = key
        self._screens[key].tkraise()
        for nav_key, btn in self._nav_buttons.items():
            if nav_key == key:
                btn.configure(fg_color=PALETTE.bg_card_alt, text_color=PALETTE.accent_cyan)
            else:
                btn.configure(fg_color="transparent", text_color=PALETTE.text_primary)

        if key == "performance":
            self._perf_screen.refresh(redraw_chart=True)

    def handle_start(self) -> None:
        """Reset any emergency stop, start webcam + MediaPipe, and activate control."""
        self._save_toast.configure(text="Starting webcam & hand tracking...", text_color=PALETTE.accent_cyan)
        self.update_idletasks()
        ok = self._pipeline.start(activate_control=True)
        if not ok:
            snap, _ = self._pipeline.get_snapshot()
            self._save_toast.configure(
                text=snap.last_error or "Camera start failed",
                text_color=PALETTE.danger,
            )
        else:
            self._save_toast.configure(text="Virtual Mouse started", text_color=PALETTE.success)
        self._sync_live_ui_once()

    def handle_stop(self) -> None:
        """Stop camera & CV pipeline cleanly and release webcam."""
        self._pipeline.stop()
        self._save_toast.configure(text="Virtual Mouse stopped", text_color=PALETTE.text_muted)
        self._sync_live_ui_once()

    def handle_pause(self) -> None:
        """Pause desktop mouse control while keeping tracking preview alive."""
        self._pipeline.pause_control()
        self._save_toast.configure(text="Controls paused", text_color=PALETTE.warning)
        self._sync_live_ui_once()

    def handle_resume(self) -> None:
        """Resume desktop mouse control."""
        if not self._pipeline.is_running:
            self.handle_start()
        else:
            self._pipeline.resume_control()
            self._save_toast.configure(text="Controls resumed", text_color=PALETTE.success)
            self._sync_live_ui_once()

    def handle_emergency_stop(self) -> None:
        """Immediately trigger emergency stop across FSM and safety state."""
        self._pipeline.emergency_stop("Dashboard Emergency Stop button")
        self._save_toast.configure(text="EMERGENCY STOP ACTIVE", text_color=PALETTE.danger)
        self._sync_live_ui_once()

    def handle_reset_emergency_stop(self) -> None:
        """Safely clear an active emergency stop back to STANDBY before activation."""
        self._pipeline.reset_emergency_stop()
        self._save_toast.configure(text="Emergency stop reset — ready to start", text_color=PALETTE.warning)
        self._sync_live_ui_once()

    def _on_toggle_roi(self, enabled: bool) -> None:
        self._config.ui.show_roi_overlay = bool(enabled)
        self.handle_config_updated(self._config)

    def handle_config_updated(self, config: AppConfig) -> None:
        """Propagate live setting edits to the active pipeline and sync screens."""
        self._config = config
        self._pipeline.apply_config(config)
        self._home_screen.sync_from_config(config)

    def handle_save_config(self) -> None:
        """Persist current AppConfig to config.json."""
        save_config(self._config, self._config_path)
        self._save_toast.configure(
            text=f"Saved to {self._config_path.name}",
            text_color=PALETTE.success,
        )

    def handle_reset_config(self) -> None:
        """Reset settings to defaults and refresh all UI controls."""
        self._config = reset_to_defaults(self._config_path)
        self._pipeline.apply_config(self._config)
        self._home_screen.sync_from_config(self._config)
        self._gestures_screen.sync_from_config(self._config)
        self._settings_screen.sync_from_config(self._config)
        self._save_toast.configure(text="Settings reset to defaults", text_color=PALETTE.warning)

    def _sync_live_ui_once(self) -> None:
        """Synchronize topbar pills and active screen immediately from pipeline state."""
        if self._is_closing:
            return
        telemetry, pil_image = self._pipeline.get_snapshot()

        if telemetry.camera_connected:
            self._cam_pill.set_status("ONLINE", PALETTE.success)
        elif telemetry.running:
            self._cam_pill.set_status("RECONNECTING", PALETTE.warning)
        else:
            self._cam_pill.set_status("OFFLINE", PALETTE.text_muted)

        if telemetry.emergency_stopped:
            self._ctrl_pill.set_status("EMERGENCY STOP", PALETTE.danger)
        elif telemetry.paused:
            self._ctrl_pill.set_status("PAUSED", PALETTE.warning)
        elif telemetry.control_enabled:
            self._ctrl_pill.set_status("ACTIVE", PALETTE.success)
        else:
            self._ctrl_pill.set_status("STANDBY", PALETTE.text_muted)

        if self._current_screen == "home":
            self._home_screen.refresh(telemetry, pil_image)
        elif self._current_screen == "tracking":
            self._tracking_screen.refresh(telemetry, pil_image)
        elif self._current_screen == "performance":
            self._chart_tick += 1
            self._perf_screen.refresh(redraw_chart=(self._chart_tick % 10 == 0))

    def _schedule_ui_refresh(self) -> None:
        """Periodic Tkinter UI refresh aligned with preview_fps_limit."""
        if self._is_closing:
            return
        self._sync_live_ui_once()
        interval_ms = max(20, int(1000 / max(10, self._config.ui.preview_fps_limit)))
        self._refresh_job = self.after(interval_ms, self._schedule_ui_refresh)

    def on_closing(self) -> None:
        """Gracefully stop background threads and close the desktop window."""
        self._is_closing = True
        if self._refresh_job is not None:
            try:
                self.after_cancel(self._refresh_job)
            except Exception:  # noqa: BLE001
                pass
            self._refresh_job = None
        self._pipeline.stop()
        self.destroy()


def launch_desktop_app(
    config: AppConfig,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> int:
    """Create and run the AI Virtual Mouse CustomTkinter application."""
    app = VirtualMouseApp(config=config, config_path=config_path, probe_cameras=True)
    app.mainloop()
    return 0
