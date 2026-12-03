"""Application entry point, diagnostics, and Phase 2 live detection preview."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

import cv2

from config import (
    DEFAULT_CONFIG_PATH,
    HAND_LANDMARKER_MODEL_PATH,
    AppConfig,
    ensure_project_directories,
    load_config,
    reset_to_defaults,
    save_config,
)
from interface.dashboard import launch_desktop_app
from modules.camera_manager import CameraError, CameraManager, list_available_cameras
from modules.evaluator import (
    run_full_evaluation,
    save_evaluation_charts,
    save_evaluation_json,
)
from modules.cursor_controller import CursorController
from modules.gesture_recognition import GestureRecognizer, GestureType
from modules.gesture_state_machine import (
    FSMState,
    GestureStateMachine,
    SafetyHotkeyMonitor,
)
from modules.hand_detector import (
    HandDetector,
    HandDetectorError,
    ensure_hand_landmarker_model,
)
from modules.hand_landmarks import HandLandmarkVisualizer
from modules.mouse_actions import MouseActionExecutor
from utils.helpers import EnvironmentStatus, FrameTimer, check_environment, setup_logging


def format_environment_report(status: EnvironmentStatus) -> str:
    """Format an EnvironmentStatus snapshot into a readable console report."""
    lines = [
        "=" * 64,
        "AI VIRTUAL MOUSE - ENVIRONMENT & ARCHITECTURE CHECK",
        "=" * 64,
        f"Python Version : {status.python_version}",
        f"Platform       : {status.platform_info}",
        (
            f"Screen Size    : {status.screen_resolution[0]}x{status.screen_resolution[1]}"
            if status.screen_resolution
            else "Screen Size    : unavailable"
        ),
        (
            "MediaPipe Tasks: READY (HandLandmarker)"
            if status.mediapipe_tasks_available
            else "MediaPipe Tasks: UNAVAILABLE"
        ),
        (
            f"Model Asset    : PRESENT ({HAND_LANDMARKER_MODEL_PATH})"
            if status.hand_landmarker_model_present
            else f"Model Asset    : MISSING ({HAND_LANDMARKER_MODEL_PATH})"
        ),
        "-" * 64,
        "Dependencies:",
    ]
    for package_name, (ok, info) in status.dependencies.items():
        badge = "[OK]" if ok else "[MISSING]"
        lines.append(f"  {badge:<9} {package_name:<18} {info}")
    lines.append("=" * 64)
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for diagnostics, camera tools, and preview."""
    parser = argparse.ArgumentParser(
        prog="ai-virtual-mouse",
        description="AI Virtual Mouse - Intelligent Hand Gesture Control System",
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Verify Python runtime, required libraries, and screen detection.",
    )
    parser.add_argument(
        "--verify-config",
        action="store_true",
        help="Load, validate, and persist config.json.",
    )
    parser.add_argument(
        "--reset-config",
        action="store_true",
        help="Reset config.json to factory defaults.",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Download the MediaPipe hand_landmarker.task model if missing.",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Probe and display available webcam indices.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Launch the Phase 2 live webcam & hand detection preview window.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="Override configured camera index for --preview.",
    )
    parser.add_argument(
        "--show-ids",
        action="store_true",
        help="Overlay landmark indices (0-20) in --preview mode.",
    )
    parser.add_argument(
        "--enable-cursor",
        action="store_true",
        help="Allow --preview to move the OS cursor on MOVE_CURSOR gestures.",
    )
    parser.add_argument(
        "--enable-actions",
        action="store_true",
        help="Allow --preview to execute real OS mouse clicks on click gestures.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the CustomTkinter desktop dashboard (default when no flags are set).",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run automated multi-condition evaluation & generate Matplotlib charts.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Optional custom path to configuration JSON file.",
    )
    return parser.parse_args(argv)


def bootstrap(
    config_path: Path = DEFAULT_CONFIG_PATH,
    reset: bool = False,
) -> tuple[AppConfig, EnvironmentStatus]:
    """Initialize directories, logging, configuration, and runtime diagnostics."""
    ensure_project_directories()
    logger = setup_logging()

    config = reset_to_defaults(config_path) if reset else load_config(config_path)
    save_config(config, config_path)
    status = check_environment(Path(config.hand_tracking.model_path))

    logger.info(
        "Bootstrap complete | Python %s | Deps ready: %s | Screen: %s",
        status.python_version,
        status.all_dependencies_ready,
        status.screen_resolution,
    )
    return config, status


def run_live_detection_preview(
    config: AppConfig,
    show_landmark_ids: bool = False,
    enable_cursor: bool = False,
    enable_actions: bool = False,
) -> int:
    """Run the real-time webcam + FSM + safety-interlocked preview loop."""
    window_title = f"{config.ui.app_title} - FSM & Safety Preview (Q/ESC quit, SPACE pause)"
    timer = FrameTimer(window_size=30)
    visualizer = HandLandmarkVisualizer(config.hand_tracking)
    recognizer = GestureRecognizer(config.gesture)
    cursor_ctrl = CursorController(
        config.cursor,
        enable_pyautogui_failsafe=config.safety.enable_pyautogui_failsafe,
    )
    mouse_exec = MouseActionExecutor(
        config.gesture,
        enable_pyautogui_failsafe=config.safety.enable_pyautogui_failsafe,
        dry_run=not enable_actions,
    )
    fsm = GestureStateMachine(
        gesture_config=config.gesture,
        safety_config=config.safety,
        cursor_controller=cursor_ctrl,
        mouse_executor=mouse_exec,
        dispatch_cursor_moves=enable_cursor,
    )
    # Explicit activation via CLI flags or 'A' key in preview
    if enable_cursor or enable_actions or not config.safety.require_explicit_activation:
        fsm.activate()

    hotkeys = SafetyHotkeyMonitor(
        safety_config=config.safety,
        on_emergency_stop=lambda: fsm.emergency_stop("Global hotkey emergency stop"),
        on_toggle_pause=fsm.toggle_pause,
    )
    hotkeys.start()
    last_sequence = -1

    try:
        with CameraManager(config.camera) as camera, HandDetector(
            config.hand_tracking,
            running_mode="VIDEO",
        ) as detector:
            while True:
                packet = camera.read_latest_frame(copy=True)
                if packet is None or packet.sequence_id == last_sequence:
                    time.sleep(0.004)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                    continue

                last_sequence = packet.sequence_id
                result = detector.detect(packet.frame, timestamp_ms=packet.timestamp_ms)
                timer.tick(processing_latency_ms=result.inference_time_ms)

                primary_hand = result.select_primary_hand(
                    config.hand_tracking.preferred_handedness
                )
                prediction = recognizer.recognize(primary_hand)
                fsm_out = fsm.step(prediction, timestamp_sec=time.monotonic())
                annotated = visualizer.draw(
                    packet.frame,
                    result,
                    primary_hand=primary_hand,
                    show_landmark_ids=show_landmark_ids,
                )

                tip_norm = (
                    (prediction.geometry.index_tip.x, prediction.geometry.index_tip.y)
                    if prediction.geometry is not None
                    else None
                )
                if config.ui.show_roi_overlay:
                    cursor_ctrl.draw_control_roi(annotated, active_tip_norm=tip_norm)

                status_text = (
                    f"Primary: {primary_hand.handedness} ({primary_hand.handedness_score:.0%})"
                    if primary_hand is not None
                    else "NO HAND DETECTED"
                )
                geom_line = "Fingers: - | T-I: - | T-M: -"
                if prediction.geometry is not None:
                    geom = prediction.geometry
                    geom_line = (
                        f"Fingers: {geom.finger_states.compact_label()} | "
                        f"T-I: {geom.normalized_distances['thumb_index']:.2f} | "
                        f"T-M: {geom.normalized_distances['thumb_middle']:.2f}"
                    )

                cursor_pos = (
                    f"({fsm_out.cursor_update.screen_x}, {fsm_out.cursor_update.screen_y})"
                    if fsm_out.cursor_update is not None
                    else "HOLD"
                )
                stats = fsm_out.stats
                actions_mode = "LIVE" if enable_actions else "DRY-RUN"
                hud_lines = [
                    f"FPS: {timer.fps:.1f} | Cam: {packet.capture_fps:.1f} | Latency: {timer.avg_latency_ms:.1f} ms",
                    f"Hands: {result.hand_count} | {status_text} | FSM: {fsm_out.state.value}",
                    geom_line,
                    f"Gesture: {prediction.stable_gesture.value} (conf {prediction.confidence:.0%}) | Cursor: {cursor_pos}",
                    f"Actions [{actions_mode}]: L={stats.left_clicks} R={stats.right_clicks} D={stats.double_clicks} Scr={stats.scroll_actions} Drg={stats.drag_operations}",
                    f"Keys: A=Activate SPACE=Pause Q/ESC=Quit | Stop Hotkey: {config.safety.emergency_stop_hotkey}",
                ]
                for idx, line in enumerate(hud_lines):
                    color = (0, 90, 255) if fsm_out.state in (FSMState.PAUSED, FSMState.EMERGENCY_STOPPED) else (0, 212, 255)
                    cv2.putText(
                        annotated,
                        line,
                        (14, 28 + idx * 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imshow(window_title, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    fsm.toggle_pause()
                elif key in (ord("a"), ord("A")):
                    fsm.activate()
    except (CameraError, HandDetectorError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        hotkeys.stop()
        fsm.shutdown()
        cv2.destroyAllWindows()

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the AI Virtual Mouse CLI for diagnostics or Phase 2 live preview."""
    args = parse_args(argv)
    config, status = bootstrap(config_path=args.config, reset=args.reset_config)

    if args.camera_index is not None:
        config.camera.camera_index = max(0, int(args.camera_index))

    if args.download_model:
        try:
            model_path = ensure_hand_landmarker_model(
                Path(config.hand_tracking.model_path),
                download_if_missing=True,
            )
            print(f"HandLandmarker model ready at: {model_path}")
            status = check_environment(model_path)
        except HandDetectorError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    if args.list_cameras:
        cameras = list_available_cameras()
        print(f"Detected camera indices: {cameras if cameras else 'None'}")
        return 0

    if args.evaluate:
        report = run_full_evaluation()
        chart_path = save_evaluation_charts(report)
        json_path = save_evaluation_json(report)
        print("=" * 64)
        print("AI VIRTUAL MOUSE - PERFORMANCE EVALUATION SUMMARY")
        print("=" * 64)
        print(f"Gesture Accuracy      : {report.gesture_accuracy_pct:.2f}%")
        print(f"False Activation Rate : {report.false_activation_rate_pct:.2f}%")
        print(
            f"Cursor RMS Error      : {report.raw_cursor_rms_error_px:.2f}px -> "
            f"{report.smoothed_cursor_rms_error_px:.2f}px (-{report.jitter_reduction_pct:.1f}%)"
        )
        print(
            f"MediaPipe Throughput  : {report.mediapipe_avg_fps:.1f} FPS "
            f"({report.mediapipe_avg_latency_ms:.2f} ms/frame)"
        )
        print(f"FSM Logic Stress Rate : {report.fsm_stress_fps:.1f} frames/sec")
        print("-" * 64)
        for cond in report.conditions:
            badge = "[PASS]" if cond.passed else "[FAIL]"
            print(f"  {badge} {cond.name:<34} {cond.metric_label}")
        print("-" * 64)
        print(f"Saved chart : {chart_path}")
        print(f"Saved JSON  : {json_path}")
        print("=" * 64)
        return 0 if all(c.passed for c in report.conditions) else 1

    if args.preview:
        if not status.all_dependencies_ready:
            print(
                "ERROR: Missing required dependencies. Run: pip install -r requirements.txt",
                file=sys.stderr,
            )
            return 1
        return run_live_detection_preview(
            config,
            show_landmark_ids=args.show_ids,
            enable_cursor=args.enable_cursor,
            enable_actions=args.enable_actions,
        )

    if args.check_env or args.verify_config or args.reset_config:
        print(format_environment_report(status))
        if args.verify_config or args.reset_config:
            print(f"Configuration verified at: {args.config.resolve()}")
        return 0 if status.all_dependencies_ready else 1

    if not status.all_dependencies_ready:
        print(format_environment_report(status))
        print(
            "ERROR: One or more required libraries are missing. "
            "Run: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    return launch_desktop_app(config=config, config_path=args.config)


if __name__ == "__main__":
    raise SystemExit(main())
