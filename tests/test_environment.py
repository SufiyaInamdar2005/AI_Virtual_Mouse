"""Phase 1 verification tests for environment, configuration, and core utilities."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import main as app_main
from config import (
    BASE_DIR,
    AppConfig,
    load_config,
    reset_to_defaults,
    save_config,
)
from utils.helpers import FrameTimer, ThreadSafeState, check_environment


def test_project_directory_structure_exists() -> None:
    """Verify all required Phase 1 architectural directories are present."""
    expected_dirs = [
        "modules",
        "interface",
        "utils",
        "assets",
        "assets/icons",
        "models",
        "tests",
        "logs",
    ]
    for rel_path in expected_dirs:
        assert (BASE_DIR / rel_path).is_dir(), f"Missing directory: {rel_path}"


def test_environment_dependencies_and_mediapipe_tasks() -> None:
    """Ensure all core runtime libraries and MediaPipe HandLandmarker API load cleanly."""
    status = check_environment()
    assert status.all_dependencies_ready, f"Unready dependencies: {status.dependencies}"
    assert status.mediapipe_tasks_available is True
    assert status.screen_resolution is not None
    assert status.screen_resolution[0] > 0 and status.screen_resolution[1] > 0


def test_config_roundtrip_and_validation(tmp_path: Path) -> None:
    """Verify AppConfig clamps out-of-range values and persists safely to JSON."""
    cfg_path = tmp_path / "test_config.json"

    cfg = AppConfig()
    cfg.camera.frame_width = 99999
    cfg.cursor.sensitivity = -5.0
    cfg.gesture.pinch_threshold_norm = 0.40
    cfg.gesture.pinch_release_threshold_norm = 0.20  # Must be clamped above pinch threshold
    cfg.validate()

    assert cfg.camera.frame_width == 3840
    assert cfg.cursor.sensitivity == 0.3
    assert cfg.gesture.pinch_release_threshold_norm > cfg.gesture.pinch_threshold_norm

    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.to_dict() == cfg.to_dict()

    # Corrupt config file should fall back gracefully to defaults
    cfg_path.write_text("{broken json", encoding="utf-8")
    recovered = load_config(cfg_path)
    assert recovered.to_dict() == AppConfig().validate().to_dict()

    # Reset restores defaults cleanly
    loaded_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(loaded_dict, dict)
    reset_cfg = reset_to_defaults(cfg_path)
    assert reset_cfg.ui.app_title == "AI VIRTUAL MOUSE"


def test_frame_timer_tracks_fps_and_latency() -> None:
    """Verify FrameTimer computes positive rolling FPS and latency averages."""
    timer = FrameTimer(window_size=5)
    assert timer.fps == 0.0
    assert timer.avg_latency_ms == 0.0

    timer.tick(processing_latency_ms=4.0)
    time.sleep(0.015)
    timer.tick(processing_latency_ms=6.0)

    assert timer.fps > 0.0
    assert 4.9 <= timer.avg_latency_ms <= 5.1

    timer.reset()
    assert timer.fps == 0.0
    assert timer.avg_latency_ms == 0.0


def test_thread_safe_state_concurrent_updates() -> None:
    """Verify ThreadSafeState remains consistent across concurrent writer threads."""
    state = ThreadSafeState({"counter": 0})
    errors: list[Exception] = []

    def worker(worker_id: int) -> None:
        try:
            for step in range(50):
                state.set(f"worker_{worker_id}", step)
                _ = state.snapshot()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(idx,)) for idx in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    snap = state.snapshot()
    for idx in range(4):
        assert snap[f"worker_{idx}"] == 49


def test_main_cli_check_env(tmp_path: Path) -> None:
    """Verify main.py CLI executes cleanly with --check-env and --verify-config."""
    cfg_file = tmp_path / "cli_config.json"
    exit_code = app_main.main(["--check-env", "--verify-config", "--config", str(cfg_file)])
    assert exit_code == 0
    assert cfg_file.exists()
