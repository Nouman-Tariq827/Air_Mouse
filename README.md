# AI Air Mouse

Camera-based virtual mouse for Windows 10/11. Control the desktop cursor with
hand gestures using a normal laptop or USB webcam. Everything runs locally: no
paid APIs, no cloud inference, no subscription.

> Status: **v0.1 air-cursor milestone**. The index fingertip moves the cursor
> in real time with adaptive smoothing. Clicks are intentionally disabled in
> this phase; right click, drag-and-drop and scroll remain on the roadmap.

## Features (v0.1)

| Input | Action | Status |
| --- | --- | --- |
| Index fingertip (landmark 8) | Move the cursor | Implemented |
| `P` key | Pause / resume cursor movement | Implemented |
| `R` key | Reset smoothing (recentre immediately) | Implemented |
| `Q` / `Esc` | Quit | Implemented |
| Thumb + index pinch | Left click | Planned (disabled) |
| Two quick pinches | Right click | Planned |
| Pinch and hold | Drag and drop | Planned |
| Two-finger movement | Scroll | Planned |

## Requirements

- Windows 10 or Windows 11 (x64)
- Python 3.10-3.13 (tested with 3.12.3)
- A webcam (built-in or USB)

## Setup

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Download the MediaPipe hand-landmark model (one-time, ~7.5 MB)
python scripts\download_models.py

# 4. Verify the model and camera without moving the mouse
python main.py --check

# 5. Run
python main.py
```

If PowerShell blocks activation, either use `cmd` (`.venv\Scripts\activate.bat`)
or run tools directly through `.venv\Scripts\python.exe`.

## Usage

```powershell
python main.py              # camera 0, preview window on
python main.py --camera 1   # second webcam
python main.py --no-preview # invisible mode (stop with Ctrl+C)
python main.py --check      # headless self-test
```

- Extend your index finger; the fingertip follows the cursor. Other fingers can
  stay relaxed. Movement stops automatically when the hand leaves the frame.
- Press `P` in the preview window to pause or resume and `R` to reset smoothing.
- Press `Q` or `Esc` in the preview window to quit. With `--no-preview`, stop
  with `Ctrl+C`.
- **No clicks are sent in this phase.** `clicks_enabled` stays `False` and
  `CursorMover` never calls click, drag or scroll methods.
- **Emergency stop:** the PyAutoGUI fail-safe is enabled. Slam the physical
  mouse into a screen corner to abort immediately. The controller also keeps a
  one-pixel inset so normal edge tracking cannot trip the fail-safe by accident.

The active area is the central 64% of the camera image (configurable via
`active_area_margin` in `src/air_mouse/config.py`). Increase
`cursor_sensitivity` (0.5-3.0) to make the cursor cover the screen faster. The
on-screen box in the preview shows the active area.

### Using a phone as the camera (future-ready)

`--camera` accepts any stream URL that OpenCV can open, so LAN camera apps such
as IP Webcam can already be used, e.g.:

```powershell
python main.py --camera "http://192.168.1.20:8080/video"
```

Keep the phone and PC on the same network. This is the intended path for future
Android/iPhone support.

### Webcam smoke test

A standalone camera check that does not load MediaPipe or control the mouse:

```powershell
python scripts\webcam_test.py                       # live preview, q/Esc to quit
python scripts\webcam_test.py --seconds 5 --no-preview
python scripts\webcam_test.py --camera 1 --snapshot test.jpg
```

It prints the negotiated resolution and measured FPS, so it is also useful when
diagnosing camera problems.

### Hand-tracking validation (no mouse control)

Validates the tracking pipeline in isolation: draws all 21 landmarks and
connections, shows FPS and detection status, and never loads the gesture engine
or mouse controller.

```powershell
python scripts\hand_tracking_test.py                          # live preview, Q/Esc to quit
python scripts\hand_tracking_test.py --no-preview --seconds 5
python scripts\hand_tracking_test.py --max-hands 2
python scripts\hand_tracking_test.py --image hand.jpg --output annotated.jpg
python scripts\hand_tracking_test.py --image hand.jpg --benchmark 100
```

Headless mode stops after `--seconds` (default 5 s) and prints a summary.
`--require-hand` makes the script exit non-zero when no hand is visible, which is
useful for CI or automated validation.

## Architecture

```
main.py                     thin launcher (adds src/ to sys.path)
src/air_mouse/
  app.py                    frame loop, CLI, --check self-test
  camera.py                 FrameSource protocol + OpenCV source (index or URL)
  hand_tracker.py           MediaPipe Tasks HandLandmarker wrapper (VIDEO mode)
  landmarks.py              landmark indices, geometry helpers
  cursor.py                 map + smooth + move pipeline for air-cursor mode
  gestures.py               gesture state machine (kept for the click milestone)
  mouse_controller.py       safe PyAutoGUI wrapper (fail-safe, min movement)
  smoothing.py              One Euro filter (adaptive jitter removal)
  mapping.py                camera -> screen mapping with margin + sensitivity
  overlay.py                preview drawing (skeleton, fingertip, HUD)
  config.py                 typed, frozen settings
  logging_setup.py          console + rotating file logging
scripts/download_models.py  one-time model download
scripts/webcam_test.py      camera smoke test (no MediaPipe, no mouse)
scripts/hand_tracking_test.py  tracking validation (landmarks, FPS, headless mode)
tests/                      standard-library unittest suite
models/                     hand_landmarker.task (not committed)
logs/                       air_mouse.log (not committed)
```

### Design decisions

- **MediaPipe Tasks API, not legacy Solutions.** MediaPipe 0.10.31 removed
  `mp.solutions`; this project uses `mp.tasks.vision.HandLandmarker` (VIDEO
  mode) so it stays supported. Inference is on-device and fully offline after
  the one-time model download.
- **One Euro filter.** Adaptive smoothing removes cursor jitter without adding
  noticeable latency during fast movement. Implemented in NumPy-free plain
  Python to avoid extra dependencies.
- **Scale-invariant gestures.** Pinch and finger-extension tests normalise
  distances by the hand size (wrist to middle MCP), so thresholds work at any
  resolution and distance from the camera.
- **Edge reachability.** A configurable margin maps the central part of the
  frame to the full screen, letting the cursor reach every edge.
- **Cursor pipeline isolated from gestures.** `CursorMover` composes mapping,
  smoothing and the mouse protocol, so air-cursor movement is tested end-to-end
  with a fake mouse and no clicks or camera dependency.
- **Gesture engine kept dormant.** Pinch/click logic remains unit-tested but the
  app does not instantiate it in this phase (`clicks_enabled=False` by default).
- **Edge safety.** Mapping clamps to screen pixels, the cursor controller clamps
  again with a one-pixel inset, and PyAutoGUI's corner fail-safe stays enabled.
- **Extensible camera.** `FrameSource` is a protocol; `OpenCVCameraSource`
  already accepts indexes *and* URLs. Phone cameras and other transports can be
  added without changing the app loop.

## Tests

```powershell
python -m unittest discover -s tests -t . -v
```

The suite covers smoothing, coordinate mapping (including sensitivity and
bounds), landmark geometry, the cursor pipeline (missing hand, pause/resume,
smoothing reset), mouse clamping and the dormant gesture state machine.
`scripts\hand_tracking_test.py` validates live tracking without touching the
mouse, and `python main.py --check` validates the model + camera pipeline.

## Verified build

Checked on Windows 11 (10.0.26300), Python 3.12.3, MediaPipe 1.3.0 on 2026-12-10:

- 48/48 unit tests pass.
- Phase 3 cursor validation with a fake mouse (real camera / model, no OS cursor
  movement, no clicks):
  - Headless webcam: 180 frames in 10.72 s (16.8 FPS); no hand in view, so the
    pipeline stayed in `NO HAND` and sent zero moves/clicks (safe stop).
  - Pointing-hand photo: 120/120 frames detected, 120 cursor moves, 43 FPS,
    all coordinates inside 1920x1080, zero clicks.
  - Pause window produced `PAUSED` with no movement; missing hand resets the
    smoothing filters so the cursor does not jump on reacquisition.
- Phase 2 tracking validation (`scripts\hand_tracking_test.py`):
  - Live webcam: 129 frames in 5.02 s (25.7 FPS) at 640x480, no false detections.
  - Pointing-hand photo: 21 landmarks, score 0.993.
  - Two-hand photo: 42 landmarks (2 x 21), scores 0.936 and 0.962.
- Pure still-image inference benchmark: 32.2 FPS (419x419, VIDEO tracking mode).
- `python main.py --check` loads the model, opens the webcam at 640x480 and runs
  inference without errors.
- Automated runs never injected clicks or moved the real cursor. Run
  `python main.py` interactively to feel the movement; clicks are disabled by
  design in this phase.

## Troubleshooting

- **Camera will not open:** close Teams/Zoom/OBS and retry, or pick another
  index with `--camera 1`. Check Windows camera privacy settings.
- **Model not found:** run `python scripts/download_models.py`.
- **Cursor jitter:** lower `smoothing_min_cutoff` or raise
  `active_area_margin` in `src/air_mouse/config.py`.
- **Cursor too slow / too twitchy:** adjust `cursor_sensitivity` (0.5-3.0).
- **No movement with a visible hand:** confirm the preview highlights the index
  fingertip; press `P` if the HUD says `PAUSED`.
- **Clicks:** not implemented in this phase; they are intentionally disabled.
- **Logs:** see `logs/air_mouse.log`; use `--log-level DEBUG` for details.

## Roadmap

1. Right click (two quick pinches) with double-pinch detection.
2. Drag and drop (pinch-and-hold with cursor follow).
3. Two-finger scrolling.
4. PySide6 desktop UI (live preview, gesture toggles, sensitivity sliders).
5. Phone camera presets and auto-discovery.

## Privacy

Video is processed locally and never uploaded. The only network access is the
one-time model download in `scripts/download_models.py`.
