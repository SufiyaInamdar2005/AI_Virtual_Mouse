"""Real-time performance telemetry collector and Matplotlib chart builder."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

from matplotlib.figure import Figure

from modules.gesture_recognition import GestureType


@dataclass(frozen=True)
class PerformanceSnapshot:
    """Point-in-time performance metrics summary."""

    uptime_sec: float
    total_frames: int
    frames_with_hand: int
    hand_detection_rate_pct: float
    current_fps: float
    avg_fps: float
    current_latency_ms: float
    avg_latency_ms: float
    p95_latency_ms: float
    gesture_counts: Dict[str, int]
    false_activation_events: int


class PerformanceMonitor:
    """Thread-safe collector for FPS, latency, hand detection rate, and gesture history."""

    def __init__(self, max_samples: int = 180) -> None:
        if max_samples < 10:
            raise ValueError("max_samples must be at least 10.")
        self._lock = threading.RLock()
        self._max_samples = int(max_samples)
        self._start_time: float = time.monotonic()

        self._fps_history: Deque[float] = deque(maxlen=self._max_samples)
        self._latency_history_ms: Deque[float] = deque(maxlen=self._max_samples)
        self._timestamps_sec: Deque[float] = deque(maxlen=self._max_samples)

        self._total_frames: int = 0
        self._frames_with_hand: int = 0
        self._gesture_counts: Counter[str] = Counter()
        self._recent_events: Deque[Tuple[float, str]] = deque(maxlen=50)
        self._false_activation_events: int = 0

    def record_frame(
        self,
        fps: float,
        latency_ms: float,
        hand_detected: bool,
        gesture: GestureType,
        action_label: str = "NONE",
        confidence: float = 0.0,
    ) -> None:
        """Record metrics from a single processed pipeline frame."""
        now = time.monotonic()
        with self._lock:
            elapsed = max(0.0, now - self._start_time)
            self._total_frames += 1
            if hand_detected:
                self._frames_with_hand += 1

            self._fps_history.append(max(0.0, float(fps)))
            self._latency_history_ms.append(max(0.0, float(latency_ms)))
            self._timestamps_sec.append(elapsed)

            if gesture != GestureType.NO_HAND:
                self._gesture_counts[gesture.value] += 1
                if action_label != "NONE" and confidence < 0.55:
                    self._false_activation_events += 1

            if action_label != "NONE":
                self._recent_events.append((elapsed, f"{action_label} ({gesture.value})"))

    def record_event(self, description: str) -> None:
        """Append a discrete system or safety event to the recent log."""
        with self._lock:
            elapsed = max(0.0, time.monotonic() - self._start_time)
            self._recent_events.append((elapsed, description))

    def get_history(self) -> Tuple[List[float], List[float], List[float]]:
        """Return copies of (timestamps_sec, fps_series, latency_ms_series)."""
        with self._lock:
            return (
                list(self._timestamps_sec),
                list(self._fps_history),
                list(self._latency_history_ms),
            )

    def get_recent_events(self, limit: int = 12) -> List[Tuple[float, str]]:
        """Return most recent action/system events newest-first."""
        with self._lock:
            items = list(self._recent_events)
        return list(reversed(items[-max(1, limit) :]))

    def snapshot(self) -> PerformanceSnapshot:
        """Compute thread-safe summary statistics across recorded frames."""
        with self._lock:
            uptime = max(0.0, time.monotonic() - self._start_time)
            det_rate = (
                (self._frames_with_hand / self._total_frames) * 100.0
                if self._total_frames > 0
                else 0.0
            )
            fps_list = list(self._fps_history)
            lat_list = list(self._latency_history_ms)

            cur_fps = fps_list[-1] if fps_list else 0.0
            avg_fps = sum(fps_list) / len(fps_list) if fps_list else 0.0
            cur_lat = lat_list[-1] if lat_list else 0.0
            avg_lat = sum(lat_list) / len(lat_list) if lat_list else 0.0

            if lat_list:
                sorted_lat = sorted(lat_list)
                p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
                p95_lat = sorted_lat[p95_idx]
            else:
                p95_lat = 0.0

            return PerformanceSnapshot(
                uptime_sec=round(uptime, 2),
                total_frames=self._total_frames,
                frames_with_hand=self._frames_with_hand,
                hand_detection_rate_pct=round(det_rate, 2),
                current_fps=round(cur_fps, 2),
                avg_fps=round(avg_fps, 2),
                current_latency_ms=round(cur_lat, 2),
                avg_latency_ms=round(avg_lat, 2),
                p95_latency_ms=round(p95_lat, 2),
                gesture_counts=dict(self._gesture_counts),
                false_activation_events=self._false_activation_events,
            )

    def reset(self) -> None:
        """Clear all recorded telemetry samples."""
        with self._lock:
            self._start_time = time.monotonic()
            self._fps_history.clear()
            self._latency_history_ms.clear()
            self._timestamps_sec.clear()
            self._total_frames = 0
            self._frames_with_hand = 0
            self._gesture_counts.clear()
            self._recent_events.clear()
            self._false_activation_events = 0

    def export_report(self, output_path: Path) -> Path:
        """Save current performance summary and time series as JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        timestamps, fps_series, lat_series = self.get_history()
        payload = {
            "summary": asdict(self.snapshot()),
            "time_series": {
                "timestamps_sec": timestamps,
                "fps": fps_series,
                "latency_ms": lat_series,
            },
        }
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output_path

    def build_figure(self, figure: Optional[Figure] = None) -> Figure:
        """Populate a dark-themed Matplotlib Figure with FPS and latency plots."""
        fig = figure or Figure(figsize=(7.5, 4.2), dpi=100, facecolor="#11161F")
        fig.clear()

        timestamps, fps_series, lat_series = self.get_history()
        x_vals = timestamps if timestamps else [0.0]
        fps_vals = fps_series if fps_series else [0.0]
        lat_vals = lat_series if lat_series else [0.0]

        ax1 = fig.add_subplot(2, 1, 1, facecolor="#161D28")
        ax1.plot(x_vals, fps_vals, color="#00D4FF", linewidth=1.8)
        ax1.fill_between(x_vals, fps_vals, color="#00D4FF", alpha=0.14)
        ax1.set_title("Processing Throughput (FPS)", color="#E6EDF3", fontsize=10, pad=6)
        ax1.set_ylabel("FPS", color="#8B949E", fontsize=9)
        ax1.tick_params(colors="#8B949E", labelsize=8)
        ax1.grid(True, color="#263040", linestyle="--", linewidth=0.6)
        for spine in ax1.spines.values():
            spine.set_color("#2B3648")

        ax2 = fig.add_subplot(2, 1, 2, facecolor="#161D28")
        ax2.plot(x_vals, lat_vals, color="#34D399", linewidth=1.8)
        ax2.fill_between(x_vals, lat_vals, color="#34D399", alpha=0.14)
        ax2.set_title("End-to-End Frame Latency (ms)", color="#E6EDF3", fontsize=10, pad=6)
        ax2.set_xlabel("Session Time (s)", color="#8B949E", fontsize=9)
        ax2.set_ylabel("ms", color="#8B949E", fontsize=9)
        ax2.tick_params(colors="#8B949E", labelsize=8)
        ax2.grid(True, color="#263040", linestyle="--", linewidth=0.6)
        for spine in ax2.spines.values():
            spine.set_color("#2B3648")

        fig.tight_layout(pad=1.4)
        return fig
