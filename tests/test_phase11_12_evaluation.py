"""Phase 11 & 12 tests for multi-monitor bounds, calibration, and system evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from modules.evaluator import (
    run_full_evaluation,
    save_evaluation_charts,
    save_evaluation_json,
)
from utils.coordinate_mapping import calibrate_roi_margins, detect_screen_bounds


def test_detect_screen_bounds_and_calibration() -> None:
    """Screen bounds and ROI calibration margins stay within valid bounds."""
    primary = detect_screen_bounds(multi_monitor=False)
    virtual = detect_screen_bounds(multi_monitor=True)
    assert primary.width > 0 and primary.height > 0
    assert virtual.width >= primary.width and virtual.height >= primary.height

    left, right, top, bottom = calibrate_roi_margins([(0.15, 0.15), (0.85, 0.80)])
    assert 0.02 <= left <= 0.35
    assert 0.02 <= right <= 0.35
    assert 0.02 <= top <= 0.35
    assert 0.02 <= bottom <= 0.40


def test_full_evaluation_and_report_generation(tmp_path: Path) -> None:
    """run_full_evaluation passes all conditions and exports chart & JSON."""
    report = run_full_evaluation(mediapipe_frames=12, stress_frames=300)
    assert report.gesture_accuracy_pct >= 95.0
    assert report.false_activation_rate_pct == 0.0
    assert report.smoothed_cursor_rms_error_px < report.raw_cursor_rms_error_px
    assert all(c.passed for c in report.conditions)

    chart_file = save_evaluation_charts(report, tmp_path / "eval_chart.png")
    json_file = save_evaluation_json(report, tmp_path / "eval_report.json")
    assert chart_file.exists() and chart_file.stat().st_size > 1000
    parsed = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed["gesture_accuracy_pct"] == report.gesture_accuracy_pct
