# AI Virtual Mouse – Intelligent Hand Gesture Control System

A real-time, touchless computer control system powered by **Python**, **OpenCV**, **MediaPipe Tasks (`HandLandmarker`)**, **NumPy**, **PyAutoGUI**, **CustomTkinter**, **Matplotlib**, and **Pynput**.

Users control cursor motion, left/right/double clicks, smooth scrolling, drag-and-drop, and pause/resume entirely through webcam hand gestures—backed by scale-invariant geometry, an adaptive **One Euro Filter**, a conflict-free **Finite-State Machine (FSM)**, multi-layer safety interlocks, and a 7-screen dark-themed desktop application.

---

## 1. System Architecture

```text
┌───────────────────┐     ┌──────────────────────┐     ┌─────────────────────────┐
│  CameraManager    │────▶│  HandDetector        │────▶│  HandGeometryFeatures   │
│  (Threaded OpenCV)│     │  (MediaPipe Tasks    │     │  (Scale-Normalized 21   │
│  CAP_DSHOW/Flip   │     │   HandLandmarker)    │     │   Landmarks & Angles)   │
└───────────────────┘     └──────────────────────┘     └────────────┬────────────┘
                                                                    │
┌───────────────────┐     ┌──────────────────────┐     ┌────────────▼────────────┐
│  CustomTkinter UI │◀────│  GestureStateMachine │◀────│  GestureRecognizer      │
│  7-Screen App +   │     │  (Conflict-Free FSM  │     │  (Hysteresis + Temporal │
│  Matplotlib Charts│     │   + Safety Hotkeys)  │     │   Window Stabilization) │
└───────────────────┘     └──────────┬───────────┘     └─────────────────────────┘
                                     │
                    ┌────────────────┴────────────────┐
                    ▼                                 ▼
       ┌─────────────────────────┐       ┌─────────────────────────┐
       │  CursorController       │       │  MouseActionExecutor    │
       │  (ROI Map + One Euro    │       │  (Debounced Clicks,     │
       │   + Multi-Monitor)      │       │   Scroll, Drag-Drop)    │
       └─────────────────────────┘       └─────────────────────────┘
```

### Project Directory Layout

```text
AI_Virtual_Mouse/
├── main.py                      # Unified CLI & CustomTkinter app entry point
├── config.py                    # Validated dataclasses & JSON persistence (config.json)
├── requirements.txt             # Compatible dependency constraints
├── README.md                    # Complete project & evaluation documentation
├── modules/
│   ├── camera_manager.py        # Threaded webcam capture, probing, auto-reconnect
│   ├── hand_detector.py         # MediaPipe Tasks HandLandmarker wrapper & downloader
│   ├── hand_landmarks.py        # 21-point anatomical model & skeleton visualizer
│   ├── gesture_recognition.py   # Multi-feature classifier & temporal voter
│   ├── cursor_controller.py     # ROI coordinate mapper + 2D smoothers + OS dispatch
│   ├── mouse_actions.py         # PyAutoGUI clicks, fractional scroll, drag & safety
│   ├── gesture_state_machine.py # Conflict-free FSM & pynput global safety hotkeys
│   ├── performance_monitor.py   # Live FPS/latency/detection telemetry & Matplotlib plots
│   └── evaluator.py             # Automated multi-condition evaluation & chart generator
├── interface/
│   ├── dashboard.py             # 7-screen dark CustomTkinter application
│   ├── live_tracking.py         # Background CV/FSM worker + CTkImage preview panel
│   ├── settings.py              # Gesture Controls & Mouse Settings views
│   └── components.py            # Theme palette, KPI cards, pills, sliders, toggles
├── utils/
│   ├── helpers.py               # Rotating logging, FrameTimer, ThreadSafeState, diagnostics
│   ├── geometry.py              # Euclidean distances, joint angles, palm-scale normalization
│   ├── coordinate_mapping.py    # ROI mapping, sensitivity, multi-monitor & calibration
│   └── smoothing.py             # OneEuroFilter2D, ExponentialSmoother2D, MovingAverageFilter2D
├── models/                      # Stores hand_landmarker.task bundle
├── assets/icons/                # UI assets
├── tests/                       # 51 automated pytest tests across all 12 phases
└── logs/                        # Rotating logs, evaluation_charts.png, evaluation_report.json
```

---

## 2. Installation Guide

### Compatibility Notes
- **Python**: Tested on **Python 3.14.7** (compatible with **Python 3.11+**).
- **MediaPipe >= 1.0 (`mediapipe==1.2.3`)**: Uses the modern **MediaPipe Tasks `HandLandmarker`** API (`mediapipe.tasks.python.vision.HandLandmarker`), replacing the deprecated `mp.solutions.hands` namespace.
- **Verified Library Versions**:
  - `opencv-python==5.1.0`
  - `mediapipe==1.2.3`
  - `pyautogui==0.9.54`
  - `numpy==2.5.5`
  - `customtkinter==6.0.0`
  - `matplotlib==3.11.2`
  - `pillow==13.0.0`
  - `pynput==1.8.2`
  - `pytest==9.2.0`

### Setup Steps (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install all dependencies
pip install -r requirements.txt

# 3. Download the MediaPipe HandLandmarker model (if not already present in models/)
python main.py --download-model

# 4. Verify environment, screen detection, and library readiness
python main.py --check-env
```

---

## 3. Webcam Configuration Guide

1. **Discover available cameras**:
   ```powershell
   python main.py --list-cameras
   ```
2. **Recommended Environment**:
   - Place the webcam at eye/chest height facing your dominant hand at **40–70 cm**.
   - Ensure even front/ambient lighting; avoid bright windows or lamps directly behind your hand.
   - Default resolution is **1280×720 @ 30 FPS** (`flip_horizontal=True` for natural mirror-aligned movement).
3. **Adjusting in UI**: Open **Mouse Settings** (or Quick Calibration on **Home Dashboard**) to select camera index, resolution (`640x480`, `1280x720`, `1920x1080`), or toggle **Multi-Monitor Virtual Desktop**. Changes persist automatically when clicking **Save Preferences** (`config.json`).

---

## 4. Execution Instructions

| Mode | Command | Description |
| :--- | :--- | :--- |
| **Desktop App (Default)** | `python main.py` | Launches the full 7-screen dark CustomTkinter dashboard |
| **Environment Diagnostics** | `python main.py --check-env` | Checks Python, dependencies, MediaPipe Tasks, screen size, and model |
| **OpenCV Live Preview (Dry-Run)** | `python main.py --preview` | Real-time tracking, 21-point skeleton, gesture & ROI HUD (no OS clicks) |
| **OpenCV Live Preview (Full Control)** | `python main.py --preview --enable-cursor --enable-actions` | Enables live OS cursor motion and mouse actions in OpenCV preview |
| **Performance Evaluation** | `python main.py --evaluate` | Runs multi-condition benchmarks and writes charts & JSON to `logs/` |
| **Automated Test Suite** | `pytest -v` | Runs all 51 unit and integration tests |

---

## 5. Gesture Demonstration Guide

| Action | Hand Posture | Notes & Safety |
| :--- | :--- | :--- |
| **Move Cursor** | Index finger extended (`I=1, M=0, R=0, P=0`) | Smoothed with One Euro Filter inside the cyan Active Control Zone |
| **Left Click** | Quick **Thumb (4) + Index (8)** pinch & release | Debounced by `click_cooldown_sec` (`0.35s`) |
| **Drag & Drop** | Hold **Thumb (4) + Index (8)** pinch `> 0.22s`, move, then separate | Releases held button automatically if tracking is lost |
| **Right Click** | **Thumb (4) + Middle (12)** pinch while Index remains extended | Single-latch trigger per hold; prevents repeat firing |
| **Double Click** | **Thumb (4) + Index (8) + Middle (12)** triple pinch | Distinct spread metric avoids colliding with Left Click |
| **Scroll Up / Down** | **Index (8) + Middle (12)** extended together; move hand up/down | Fractional wheel accumulator for smooth scrolling |
| **Pause / Resume** | Hold **Closed Fist** steadily (`>= 0.45s`), or press **`Ctrl+Shift+P`** | Freezes cursor & disables clicks while tracking stays visible |
| **Emergency Stop** | Red **EMERGENCY STOP** button or **`Ctrl+Shift+Q`** (or corner `(0, 0)` failsafe) | Immediately releases all held mouse buttons and locks control |

---

## 6. Testing & Observed Performance Evaluation

Running `pytest -v` executes **51 automated tests** across:
- [test_environment.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_environment.py) (directory structure, dependencies, config persistence, `FrameTimer`, `ThreadSafeState`)
- [test_phase2_camera_and_detection.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_phase2_camera_and_detection.py) (threaded capture, reconnect recovery, real MediaPipe `VIDEO`/`IMAGE` inference)
- [test_phase3_landmarks.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_phase3_landmarks.py) (21 landmark anatomy, skeleton drawing)
- [test_phase4_geometry.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_phase4_geometry.py) (Euclidean distances, joint angles, scale & 90° rotation invariance)
- [test_phase5_gestures.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_phase5_gestures.py) (all gesture postures, scroll signs, pinch hysteresis, temporal voting)
- [test_coordinates.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_coordinates.py) & [test_smoothing.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_smoothing.py) (ROI mapping, multi-monitor bounds, One Euro / EMA / Moving Average, dead-zone)
- [test_phase7_clicks.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_phase7_clicks.py) & [test_phase8_scroll_and_drag.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_phase8_scroll_and_drag.py) (debounced clicks, fractional scroll, drag lifecycle, button release)
- [test_gestures.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_gestures.py) (FSM transitions, standby/pause/emergency stop, `SafetyHotkeyMonitor`)
- [test_phase10_ui_and_monitor.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_phase10_ui_and_monitor.py) (7-screen `VirtualMouseApp`, `PerformanceMonitor`, `VirtualMousePipeline`)
- [test_phase11_12_evaluation.py](file:///c:/Users/Sufiya%20Arif%20Inamdar/OneDrive/Desktop/AI_Virtual_Mouse/tests/test_phase11_12_evaluation.py) (multi-monitor bounds, ROI calibration, full evaluation suite)

### Observed Benchmark Results (`python main.py --evaluate`)
- **All 51 pytest tests**: Passed (`51 passed in 4.47s`).
- **Gesture Recognition Accuracy** (standard, `0.55x–1.45x` distance scaling, `-25°` to `+90°` orientation): **100.00%**
- **False Gesture Activation Rate** (40 accidental 1-frame glitch trials): **0.00%**
- **Cursor Jitter Reduction** (stationary noisy input with One Euro Filter): **14.30 px → 9.68 px RMS (-32.3%)**
- **MediaPipe HandLandmarker CPU Throughput** (`640×480` frames): **107.3 FPS (9.32 ms/frame)**
- **FSM Logic Stress Throughput** (`1,000` consecutive frames): **10,006.5 frames/sec**
- Generated artifacts: `logs/evaluation_charts.png` and `logs/evaluation_report.json`.

---

## 7. Troubleshooting Guide

- **Camera fails to open / black preview**: Close Zoom/Teams/OBS if another app holds the webcam, verify Windows Camera Privacy permissions, or switch camera index in **Mouse Settings** after running `python main.py --list-cameras`.
- **`hand_landmarker.task` missing offline**: Download it using `python main.py --download-model` or place the MediaPipe float16 `hand_landmarker.task` file into `models/`.
- **Cursor jumps or feels jittery**: Increase **Dead-Zone Radius** (`3.0–5.0 px`) or reduce **Sensitivity** / **Smoothing Factor** in **Mouse Settings**.
- **Unintended clicks**: Lower **Left Pinch Threshold** slightly or increase **Gesture Activation Delay** (`0.08–0.12s`) in **Gesture Controls**.
- **Regaining immediate physical mouse control**: Press **`Ctrl+Shift+Q`** or click the red **EMERGENCY STOP** button; all held mouse buttons are released immediately.

---

## 8. College Presentation Summary

1. **Problem Statement**: Traditional mice require physical contact and surface space; touchless interaction benefits accessibility, sterile environments, and smart presentations.
2. **Core Innovation**: Instead of raw pixel heuristics that break when moving closer/farther from the camera, our pipeline normalizes all landmark distances by palm scale (`wrist → middle MCP`), pairs joint-angle + radial-ratio finger extension detection with a **One Euro adaptive filter**, and arbitrates every action inside a deterministic **Finite-State Machine** with safety interlocks.
3. **Architecture & Engineering Rigor**: Layered acyclic package structure (`config → utils → modules → interface → main`), non-blocking multithreaded camera & CV pipeline, real-time CustomTkinter UI with embedded Matplotlib telemetry, and 51 automated tests.

---

## 9. Future Enhancements

- Interactive 4-corner guided calibration wizard inside the CustomTkinter UI (wired to `calibrate_roi_margins`).
- Two-hand bimanual shortcuts (e.g., left-hand modifier + right-hand cursor zoom/window snap).
- Air-drawing canvas overlay and on-screen virtual keyboard mode.
- User-trainable custom gesture profiles persisted in `config.json`.
- Optional offline voice-assisted activation/deactivation commands.
