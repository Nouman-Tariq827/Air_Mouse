# AI Air Mouse

Camera-based virtual mouse for Windows 10/11. Control the desktop cursor with
hand gestures using a normal laptop or USB webcam. Everything runs locally: no
paid APIs, no cloud inference, no subscription.

> Status: **v0.1 single-pinch click milestone**. The index fingertip moves the
> cursor, one thumb+index pinch performs one left click, and the cursor locks in
> place while pinched so the click lands where you aimed. Right click,
> drag-and-drop and scroll remain on the roadmap.

## Features (v0.1)

| Input | Action | Status |
| --- | --- | --- |
| Index fingertip (landmark 8) | Move the cursor | Implemented |
| Thumb tip (4) + index tip (8) pinch | One left click per pinch | Implemented |
| Pinch (while held) | Cursor locks at the pre-pinch position | Implemented |
| `P` key | Pause / resume all mouse actions | Implemented |
| `R` key | Reset smoothing (recentre immediately) | Implemented |
| `Q` / `Esc` | Quit | Implemented |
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
- **Left click:** bring the thumb tip and index tip together. The preview shows
  `PINCH DETECTED` and briefly `LEFT CLICK`. Release the pinch before clicking
  again. Holding a pinch never repeats the click.
- While the pinch is held, the cursor locks at the position it had just before
  the pinch and the HUD shows `PINCH LOCKED`. Small fingertip shifts caused by
  the pinch gesture therefore cannot drag the cursor away from the click target.
- When the pinch is released, tracking resumes from the locked position with a
  short ease-in, so the cursor glides back to the fingertip instead of jumping.
- Press `P` in the preview window to pause/resume **all mouse actions** and `R`
  to reset smoothing. While paused the gesture state is cleared, so after
  resuming, show an open hand before pinching again.
- Press `Q` or `Esc` in the preview window to quit. With `--no-preview`, stop
  with `Ctrl+C`.
- Clicks require one observed open-hand frame first. This prevents accidental
  clicks at startup, after a pause, or when a pinched hand re-enters the frame.
- **Emergency stop:** the PyAutoGUI fail-safe is enabled. Slam the physical
  mouse into a screen corner to abort immediately. The controller also keeps a
  one-pixel inset so normal edge tracking cannot trip the fail-safe by accident.

The active area is the central 64% of the camera image (configurable via
`active_area_margin` in `src/air_mouse/config.py`). Increase
`cursor_sensitivity` (0.5-3.0) to make the cursor cover the screen faster. The
on-screen box in the preview shows the active area.

Pinch thresholds and click timing live in `src/air_mouse/config.py`:

- `pinch_close_ratio` (default `0.28`): pinch starts below this scale-normalised
  thumb-tip/index-tip distance.
- `pinch_release_ratio` (default `0.45`): pinch releases above this value
  (hysteresis prevents flicker).
- `click_debounce_ms` (default `350`): minimum cooldown between clicks.
- `clicks_enabled` (default `True`): set to `False` to disable clicking entirely.
- `pinch_lock_cursor` (default `True`): freeze cursor movement while a pinch is
  held. Set to `False` to let the index fingertip keep moving during the pinch.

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
  gestures.py               pinch state machine (hysteresis, arming, cooldown)
  mouse_controller.py       safe PyAutoGUI wrapper (fail-safe, min movement)
  smoothing.py              One Euro filter (adaptive jitter removal)
  mapping.py                camera -> screen mapping with margin + sensitivity
  overlay.py                preview drawing (skeleton, fingertip, pinch, HUD)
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
- **Pinch state machine.** A click fires only on the open-to-pinched edge. The
  separate close/release thresholds add hysteresis, `click_debounce_ms` limits
  the rate, and an arming rule requires an open hand before each click. Holding
  a pinch therefore produces exactly one click.
- **Pinch cursor lock.** The click is detected before the cursor update and the
  cursor freezes at its pre-pinch screen position for the whole pinch. This
  removes the landmark-8 shift that otherwise pulls the cursor away during a
  pinch. Releasing eases tracking back in over a few frames, avoiding the jump
  that One Euro's speed adaptation would otherwise produce.
- **Safe pause and reacquisition.** Pausing feeds "no hand" into the gesture
  engine, clearing pinch/arming state and suppressing clicks; hand loss does the
  same automatically. Both also clear the cursor lock and smoothing state so a
  stale lock can never reappear later.
- **Edge reachability.** A configurable margin maps the central part of the
  frame to the full screen, letting the cursor reach every edge.
- **Cursor pipeline isolated from gestures.** `CursorMover` composes mapping,
  smoothing and the mouse protocol, so movement is tested independently. An
  integration test confirms the click lands at the locked pre-pinch position and
  that the cursor stays frozen for the rest of the pinch.
- **Edge safety.** Mapping clamps to screen pixels, the cursor controller clamps
  again with a one-pixel inset, and PyAutoGUI's corner fail-safe stays enabled.
- **Extensible camera.** `FrameSource` is a protocol; `OpenCVCameraSource`
  already accepts indexes *and* URLs. Phone cameras and other transports can be
  added without changing the app loop.

## Tests

```powershell
python -m unittest discover -s tests -t . -v
```

The suite covers smoothing (including filter seeding), coordinate mapping
(including sensitivity and bounds), landmark geometry, the cursor pipeline
(missing hand, pause/resume, smoothing reset, pinch freeze, no-jump resume,
stale-lock clearing), mouse clamping, single-pinch detection/release, one click
per pinch, hold suppression, cooldown, startup arming, hand-loss reset and an
integrated click-plus-pinch-lock test. `scripts\hand_tracking_test.py` validates
live tracking without touching the mouse, and `python main.py --check` validates
the model + camera pipeline.

## Verified build

Checked on Windows 11 (10.0.26300), Python 3.12.3, MediaPipe 1.3.0 on 2026-12-10:

- 63/63 unit tests pass; `compileall` is clean; `python main.py --check` opens
  the camera and model without errors.
- Phase 4 pinch-click integration with real MediaPipe landmarks from the Phase 2
  pointing-hand photo (synthetic pinch transition, fake mouse, no OS clicks):
  - Open-hand ratio `1.021`; pinched ratio `0.000`; thresholds `0.28`/`0.45`.
  - Startup with an already-pinched hand: **0 clicks**.
  - First open -> pinched transition: **1 click**; holding for 20 more frames:
    still **1 click**.
  - Release, wait 500 ms, pinch again: **2 clicks**; hand loss then reacquiring a
    pinch added **0 clicks**; an open frame followed by a pinch: **3 clicks**.
  - Cursor moved on every frame (`37` moves) and stayed inside 1920x1080. These
    runs predate the pinch lock, which now intentionally freezes the cursor while
    a pinch is held.
- Pinch-lock validation (current code, real MediaPipe landmarks with a synthetic
  pinch/shift, fake mouse, no OS input):
  - Open ratio `1.021`, pinched ratio `0.124` (thresholds `0.28`/`0.45`).
  - Click position, lock position and frozen cursor all matched (`1584, 0`).
  - Holding the pinch for 10 more frames kept clicks at **1** and added **0**
    cursor moves, even though landmark 8 had shifted.
  - Releasing toward a moved fingertip moved only **65 px** on the first frame
    (about 19% of the 335 px gap), then eased to the target `1919, 0`.
  - Hand loss cleared the lock. All 46 moves stayed inside 1920x1080.
  - Pause also clears the lock, so a stale lock cannot return (unit test).
- Phase 3 cursor validation with a fake mouse (real camera / model):
  - Headless webcam: 180 frames in 10.72 s (16.8 FPS); no hand in view, so the
    pipeline stayed in `NO HAND` and sent zero moves/clicks (safe stop).
  - Pointing-hand photo: 120/120 frames detected, 120 cursor moves, 43 FPS.
- Phase 2 tracking validation (`scripts\hand_tracking_test.py`):
  - Live webcam: 129 frames in 5.02 s (25.7 FPS) at 640x480, no false detections.
  - Pointing-hand photo: 21 landmarks, score 0.993.
  - Two-hand photo: 42 landmarks (2 x 21), scores 0.936 and 0.962.
- `python main.py --check` loads the model, opens the webcam at 640x480 and runs
  inference without errors.
- **Real-webcam limitation:** no hand was visible to the headless webcam during
  this validation, so an actual physical pinch (and the new pinch-lock feel) was
  not live-verified here. Automated runs never injected clicks or moved the real
  cursor. Run `python main.py` and pinch interactively to confirm click feel and
  tune the thresholds for your camera and lighting.

## Troubleshooting

- **Camera will not open:** close Teams/Zoom/OBS and retry, or pick another
  index with `--camera 1`. Check Windows camera privacy settings.
- **Model not found:** run `python scripts/download_models.py`.
- **Cursor jitter:** lower `smoothing_min_cutoff` or raise
  `active_area_margin` in `src/air_mouse/config.py`.
- **Cursor too slow / too twitchy:** adjust `cursor_sensitivity` (0.5-3.0).
- **No movement with a visible hand:** confirm the preview highlights the index
  fingertip; press `P` if the HUD says `PAUSED`.
- **Clicks do not fire:** check the HUD shows `Pinch: OPEN` before you pinch and
  `PINCH DETECTED` while pinched. Clicks require an open frame first, the
  `350 ms` cooldown must have elapsed, `clicks_enabled` must be `True`, and the
  app must not be paused. Raise `pinch_close_ratio` slightly if your pinch cannot
  reach the threshold.
- **Cursor stops while pinching:** expected with `pinch_lock_cursor=True`; the
  HUD shows `PINCH LOCKED`. Set `pinch_lock_cursor=False` to keep moving during
  a pinch.
- **Accidental clicks:** lower `pinch_close_ratio`, raise `click_debounce_ms`, or
  pause with `P` when clicking is not wanted.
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
