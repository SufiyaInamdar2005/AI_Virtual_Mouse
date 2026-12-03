"""Tests for webcam-to-screen coordinate mapping and ROI geometry."""

from __future__ import annotations

import math

from config import CursorConfig
from utils.coordinate_mapping import CoordinateMapper, ScreenBounds, lerp


def test_lerp_clamps_factor() -> None:
    """lerp interpolates linearly and clamps t to [0, 1]."""
    assert lerp(100.0, 200.0, 0.5) == 150.0
    assert lerp(100.0, 200.0, -0.5) == 100.0
    assert lerp(100.0, 200.0, 1.5) == 200.0


def test_coordinate_mapper_roi_center_and_bounds() -> None:
    """ROI center maps to screen center and out-of-ROI coordinates clamp safely."""
    cfg = CursorConfig(
        sensitivity=1.0,
        roi_margin_left=0.10,
        roi_margin_right=0.10,
        roi_margin_top=0.10,
        roi_margin_bottom=0.20,
    )
    bounds = ScreenBounds(origin_x=0, origin_y=0, width=1920, height=1080)
    mapper = CoordinateMapper(cfg, screen_bounds=bounds, edge_padding_px=2)

    # ROI center is x=0.50, y=0.45 -> maps to screen midpoint
    cx, cy = mapper.map_to_screen(0.50, 0.45)
    assert math.isclose(cx, (2 + 1917) / 2.0, abs_tol=1.0)
    assert math.isclose(cy, (2 + 1077) / 2.0, abs_tol=1.0)

    # Extremes clamp cleanly within edge padding
    lx, ty = mapper.map_to_screen(0.0, 0.0)
    rx, by = mapper.map_to_screen(1.0, 1.0)
    assert lx == 2.0 and ty == 2.0
    assert rx == 1917.0 and by == 1077.0


def test_coordinate_mapper_sensitivity_and_multimonitor_offset() -> None:
    """Higher sensitivity expands travel and supports non-zero screen origins."""
    cfg = CursorConfig(
        sensitivity=2.0,
        roi_margin_left=0.10,
        roi_margin_right=0.10,
        roi_margin_top=0.10,
        roi_margin_bottom=0.10,
    )
    # Secondary monitor positioned at x=-1920, y=0
    bounds = ScreenBounds(origin_x=-1920, origin_y=0, width=1920, height=1080)
    mapper = CoordinateMapper(cfg, screen_bounds=bounds, edge_padding_px=0)

    # With sensitivity 2.0, moving halfway from center (0.50) to right ROI edge (0.90) -> 0.70 reaches right edge
    sx, sy = mapper.map_to_screen(0.70, 0.50)
    assert math.isclose(sx, -1.0, abs_tol=1.0)
    assert math.isclose(sy, 1079.0 / 2.0, abs_tol=1.0)

    rx1, ry1, rx2, ry2 = mapper.roi_pixel_rect(1280, 720)
    assert (rx1, ry1, rx2, ry2) == (128, 72, 1152, 648)
