"""Tests for 2D smoothing filters and CursorController motion/deadzone guards."""

from __future__ import annotations

import numpy as np

from config import CursorConfig
from modules.cursor_controller import CursorController
from utils.coordinate_mapping import ScreenBounds
from utils.smoothing import (
    ExponentialSmoother2D,
    MovingAverageFilter2D,
    OneEuroFilter2D,
    create_filter_from_config,
)


def test_smoothing_filters_reduce_stationary_jitter() -> None:
    """OneEuro, Exponential, and MovingAverage filters all attenuate high-frequency noise."""
    rng = np.random.default_rng(42)
    noisy_points = [(500.0 + float(x), 400.0 + float(y)) for x, y in rng.normal(0.0, 12.0, size=(40, 2))]

    for flt in (
        OneEuroFilter2D(min_cutoff=1.0, beta=0.02, d_cutoff=1.0),
        ExponentialSmoother2D(alpha=0.30),
        MovingAverageFilter2D(window_size=6),
    ):
        outputs = [flt.filter(x, y, timestamp_sec=idx * (1.0 / 30.0)) for idx, (x, y) in enumerate(noisy_points)]
        raw_std = float(np.std([p[0] for p in noisy_points[10:]]))
        flt_std = float(np.std([p[0] for p in outputs[10:]]))
        assert flt_std < raw_std * 0.75


def test_one_euro_tracks_rapid_sweep_and_resets() -> None:
    """OneEuroFilter adapts cutoff during fast sweeps and resets cleanly."""
    flt = OneEuroFilter2D(min_cutoff=1.2, beta=0.08, d_cutoff=1.0)
    flt.filter(100.0, 100.0, timestamp_sec=0.0)
    # Rapid jump to 900.0 over 5 frames at 30 Hz
    x_out = 100.0
    for step in range(1, 7):
        x_out, _ = flt.filter(900.0, 100.0, timestamp_sec=step / 30.0)
    assert x_out > 750.0

    flt.reset()
    rx, ry = flt.filter(250.0, 300.0, timestamp_sec=1.0)
    assert (rx, ry) == (250.0, 300.0)


def test_create_filter_from_config_selects_expected_mode() -> None:
    """Factory creates OneEuro, Exponential, or MovingAverage per CursorConfig."""
    assert isinstance(create_filter_from_config(CursorConfig(smoothing_mode="one_euro")), OneEuroFilter2D)
    assert isinstance(create_filter_from_config(CursorConfig(smoothing_mode="exponential")), ExponentialSmoother2D)
    assert isinstance(create_filter_from_config(CursorConfig(smoothing_mode="moving_average")), MovingAverageFilter2D)


def test_cursor_controller_deadzone_pause_and_dispatch() -> None:
    """CursorController enforces dead-zone suppression, pause safety, and ROI drawing."""
    moves: list[tuple[int, int]] = []
    cfg = CursorConfig(
        sensitivity=1.0,
        smoothing_mode="exponential",
        smoothing_factor=0.5,
        dead_zone_px=4.0,
    )
    ctrl = CursorController(
        cursor_config=cfg,
        screen_bounds=ScreenBounds(0, 0, 1920, 1080),
        move_fn=lambda x, y: moves.append((x, y)),
    )

    # First move initializes position and dispatches
    u1 = ctrl.update_cursor(0.50, 0.50, timestamp_sec=0.10, active=True, dispatch_os_move=True)
    assert u1.moved is True
    assert len(moves) == 1

    # Micro-jitter smaller than dead_zone_px=4.0 should not move OS cursor
    u2 = ctrl.update_cursor(0.5005, 0.5005, timestamp_sec=0.13, active=True, dispatch_os_move=True)
    assert u2.moved is False
    assert len(moves) == 1

    # Paused state never invokes move_fn
    u_paused = ctrl.update_cursor(0.80, 0.80, timestamp_sec=0.16, active=False, dispatch_os_move=True)
    assert u_paused.paused is True
    assert u_paused.moved is False
    assert len(moves) == 1

    # Substantial move dispatches updated position
    u3 = ctrl.update_cursor(0.75, 0.30, timestamp_sec=0.20, active=True, dispatch_os_move=True)
    assert u3.moved is True
    assert len(moves) == 2

    # ROI visualization draws onto frame
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    drawn = ctrl.draw_control_roi(canvas, active_tip_norm=(0.5, 0.5))
    assert np.count_nonzero(drawn) > 0

    ctrl.reset()
    assert ctrl.last_position is None
