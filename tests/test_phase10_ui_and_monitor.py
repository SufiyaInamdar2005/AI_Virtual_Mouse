"""Phase 10 tests for PerformanceMonitor, VirtualMousePipeline, and CustomTkinter UI."""

from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image

from config import AppConfig
from interface.dashboard import VirtualMouseApp
from interface.live_tracking import VirtualMousePipeline
from modules.camera_manager import CameraManager
from modules.gesture_recognition import GestureType
from modules.performance_monitor import PerformanceMonitor
from tests.test_phase2_camera_and_detection import _FakeVideoCapture


def test_performance_monitor_metrics_chart_and_export(tmp_path: Path) -> None:
    """PerformanceMonitor computes FPS/latency/detection rates, builds Figure, and exports JSON."""
    monitor = PerformanceMonitor(max_samples=50)
    monitor.record_frame(fps=30.0, latency_ms=10.0, hand_detected=True, gesture=GestureType.MOVE_CURSOR)
    monitor.record_frame(fps=28.0, latency_ms=20.0, hand_detected=True, gesture=GestureType.LEFT_PINCH, action_label="LEFT_CLICK", confidence=0.90)
    monitor.record_frame(fps=32.0, latency_ms=15.0, hand_detected=False, gesture=GestureType.NO_HAND)
    monitor.record_frame(fps=30.0, latency_ms=12.0, hand_detected=True, gesture=GestureType.RIGHT_PINCH, action_label="RIGHT_CLICK", confidence=0.40)

    snap = monitor.snapshot()
    assert snap.total_frames == 4
    assert snap.frames_with_hand == 3
    assert snap.hand_detection_rate_pct == 75.0
    assert snap.avg_fps == 30.0
    assert snap.p95_latency_ms >= 15.0
    assert snap.false_activation_events == 1
    assert snap.gesture_counts["MOVE_CURSOR"] == 1

    fig = monitor.build_figure()
    assert len(fig.axes) == 2

    report_path = tmp_path / "perf_report.json"
    monitor.export_report(report_path)
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["summary"]["total_frames"] == 4

    monitor.reset()
    assert monitor.snapshot().total_frames == 0


def test_virtual_mouse_pipeline_error_handling_and_config_sync() -> None:
    """Pipeline handles unavailable camera gracefully and propagates config changes."""
    cfg = AppConfig()
    cfg.camera.camera_index = 99  # Unavailable index
    pipeline = VirtualMousePipeline(cfg)

    started = pipeline.start(activate_control=True)
    assert started is False
    snap, img = pipeline.get_snapshot()
    assert snap.running is False
    assert snap.last_error is not None
    assert img is None

    cfg.cursor.sensitivity = 1.8
    pipeline.apply_config(cfg)
    pipeline.emergency_stop("Test emergency")
    pipeline.stop()


def test_customtkinter_app_all_seven_screens_and_controls(tmp_path: Path) -> None:
    """VirtualMouseApp instantiates all 7 screens, updates frames/config, and closes cleanly."""
    cfg_path = tmp_path / "ui_config.json"
    cfg = AppConfig()
    app = VirtualMouseApp(config=cfg, config_path=cfg_path, probe_cameras=False)

    try:
        assert len(app._screens) == 7
        for key in ("home", "tracking", "gestures", "settings", "performance", "help", "about"):
            app.select_screen(key)
            app.update_idletasks()

        # Verify preview panel handles both RGB PIL images and None reset cleanly
        sample_img = Image.new("RGB", (320, 180), color=(20, 40, 60))
        app._home_screen.preview_panel.update_frame(sample_img)
        app._home_screen.preview_panel.update_frame(None)

        # Verify save, emergency stop, and reset flows
        app.handle_save_config()
        assert cfg_path.exists()
        app.handle_emergency_stop()
        app.handle_reset_config()
    finally:
        app.on_closing()


def test_live_tracking_start_stop_and_emergency_reset(tmp_path: Path) -> None:
    """LiveTrackingScreen Start/Stop/Reset buttons drive real pipeline, pills, and webcam release."""
    cfg_path = tmp_path / "live_ui_config.json"
    cfg = AppConfig()
    fake_cap = _FakeVideoCapture(opened=True, width=320, height=240)
    app = VirtualMouseApp(config=cfg, config_path=cfg_path, probe_cameras=False)

    # Inject deterministic fake VideoCapture into real CameraManager inside pipeline
    app._pipeline._camera = CameraManager(cfg.camera, capture_factory=lambda _idx: fake_cap)

    try:
        app.select_screen("tracking")
        app.update_idletasks()
        tracking = app._tracking_screen

        # Confirm Start/Stop buttons exist above the webcam preview
        assert tracking._start_btn.cget("text") == "START VIRTUAL MOUSE"
        assert tracking._stop_btn.cget("text") == "STOP VIRTUAL MOUSE"
        assert tracking._start_btn.master.grid_info()["row"] < tracking.preview_panel.grid_info()["row"]

        # Initial pills: OFFLINE & STANDBY
        assert app._cam_pill._value.cget("text") == "OFFLINE"
        assert app._ctrl_pill._value.cget("text") == "STANDBY"

        # Click START VIRTUAL MOUSE -> Camera ONLINE, Control ACTIVE
        tracking._start_btn.invoke()
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline:
            app._sync_live_ui_once()
            app.update_idletasks()
            if app._cam_pill._value.cget("text") == "ONLINE" and app._pipeline._latest_rgb_image is not None:
                break
            time.sleep(0.02)

        assert app._pipeline.is_running is True
        assert app._cam_pill._value.cget("text") == "ONLINE"
        assert app._ctrl_pill._value.cget("text") == "ACTIVE"
        assert app._pipeline._latest_rgb_image is not None

        # Trigger Emergency Stop, then reset safely before re-activating
        app.handle_emergency_stop()
        assert app._ctrl_pill._value.cget("text") == "EMERGENCY STOP"

        tracking._reset_stop_btn.invoke()
        app.update_idletasks()
        assert app._ctrl_pill._value.cget("text") == "STANDBY"

        # Re-start after emergency reset
        tracking._start_btn.invoke()
        app.update_idletasks()
        assert app._ctrl_pill._value.cget("text") == "ACTIVE"

        # Click STOP VIRTUAL MOUSE -> releases webcam, OFFLINE & STANDBY
        tracking._stop_btn.invoke()
        app.update_idletasks()
        assert app._pipeline.is_running is False
        assert fake_cap.released is True
        assert app._cam_pill._value.cget("text") == "OFFLINE"
        assert app._ctrl_pill._value.cget("text") == "STANDBY"
        assert app._pipeline._latest_rgb_image is None
    finally:
        app.on_closing()
