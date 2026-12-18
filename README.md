# AI Air Mouse

Camera-based virtual mouse for Windows 10/11. Control the desktop cursor with
hand gestures using a normal laptop or USB webcam. Everything runs locally: no
paid APIs, no cloud inference, no subscription.

> Status: **v0.1 pinch click milestone**. The index fingertip moves the cursor.
> One quick pinch (release, then pause) performs a left click. Two quick pinches
> perform a right click. The cursor locks in place during pinch sequences so
> clicks land where you aimed. Drag-and-drop and scroll remain on the roadmap.

## Features (v0.1)

| Input | Action | Status |
| --- | --- | --- |
| Index fingertip (landmark 8) | Move the cursor | Implemented |
| Thumb tip (4) + index tip (8) single pinch | One left click (after double-pinch window) | Implemented |
| Two quick pinches | One right click | Implemented |
| Pinch (while held / waiting) | Cursor locks at the pre-pinch position | Implemented |
| `P` key | Pause / resume all mouse actions | Implemented |
| `C` key | Toggle clicks without pausing cursor movement | Implemented |
| `R` key | Reset smoothing (recentre immediately) | Implemented |
| `Q` / `Esc` | Quit | Implemented |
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
- **Left click (single pinch):** pinch thumb tip + index tip together, then
  release. The app waits briefly (`double_pinch_window_ms`, default 400 ms) for a
  possible second pinch. If no second pinch starts, it performs one left click.
- **Right click (double pinch):** pinch, release, then pinch again before the
  waiting window expires (release the second pinch to complete it). The pending
  left click is cancelled and exactly one right click is emitted.
- While pinched or waiting for a possible second pinch, the cursor locks at the
  pre-pinch position and the HUD shows `PINCH LOCKED` / `WAITING FOR SECOND PINCH`.
  Small fingertip shifts caused by pinching cannot drag the cursor away.
- When the sequence completes/cancels, tracking resumes from the locked position
  with a short ease-in (no jump).
- Press `P` in the preview window to pause/resume **all mouse actions** and `R`
  to reset smoothing. While paused the gesture state is cleared (pending clicks
  are cancelled safely). After resuming, show an open hand before pinching again.
- Press `C` to toggle clicks on/off while cursor movement stays active. The HUD
  shows `Click: enabled` or `Click: disabled`; a disabled click sequence never
  emits a mouse click.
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
- `double_pinch_window_ms` (default `400`): max time after first pinch release
  to start a second pinch (right click). Single left click fires when this
  window expires.
- `click_debounce_ms` (default `350`): minimum cooldown between emitted click
  actions.
- `min_pinch_duration_ms` (default `0`): optional minimum pinch hold time;
  `0` keeps the default responsive behavior.
- `clicks_enabled` (default `True`): set to `False` to disable clicking entirely.
- `pinch_lock_cursor` (default `True`): freeze cursor movement while a pinch
  sequence is active.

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
  gestures.py               pinch state machine (single/double click, arming, cooldown)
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
- **Pinch state machine.** Pinch edges use hysteresis. A single pinch becomes a
  left click only after `double_pinch_window_ms` expires (so a second pinch can
  cancel it). Two quick pinches with a release between them emit one right
  click. `click_debounce_ms` rate-limits emitted actions, and an arming rule
  requires an open hand before each sequence.
- **Pinch cursor lock.** The gesture is evaluated before cursor movement and the
  cursor freezes at its pre-pinch screen position through the active pinch
  sequence (including the waiting window). This removes landmark-8 pinch shift.
  Releasing eases tracking back in over a few frames to avoid a jump.
- **Safe pause and reacquisition.** Pausing feeds "no hand" into the gesture
  engine, cancelling incomplete/pending sequences and suppressing clicks; hand
  loss does the same automatically. Both also clear the cursor lock and smoothing
  state so a stale lock can never reappear later.
- **Edge reachability.** A configurable margin maps the central part of the
  frame to the full screen, letting the cursor reach every edge.
- **Edge safety.** Mapping clamps to screen pixels, the cursor controller clamps
  again with a one-pixel inset, and PyAutoGUI's corner fail-safe stays enabled.
- **Extensible camera.** `FrameSource` is a protocol; `OpenCVCameraSource`
  already accepts indexes *and* URLs. Phone cameras and other transports can be
  added without changing the app loop.

## Tests

```powershell
python -m unittest discover -s tests -t . -v
```

The suite covers smoothing (including filter seeding), coordinate mapping,
landmark geometry, cursor pipeline (missing hand, pause/resume, smoothing reset,
pinch freeze, no-jump resume, deadzone, stale-lock clearing), mouse clamping,
single-pinch delayed left click, double-pinch right click, double-pinch
cancellation of pending left, outside-window two-left-click behavior, hold
suppression, missing-release rejection, third-pinch new sequence, cooldown,
startup arming, hand-loss/pause cancellation, and integrated cursor-lock click
position tests. `scripts\hand_tracking_test.py` validates live tracking without
touching the mouse, and `python main.py --check` validates the model + camera
pipeline.

## Verified build

Checked on Windows 11, Python 3.12.3, MediaPipe 1.3.0 on 2026-12-15:

- 75/75 unit tests pass; `compileall` is clean; `python main.py --check` opens
  the camera and model without errors.
- Phase 5 gesture logic (deterministic fake-clock tests, no OS clicks):
  - Single pinch + release + window timeout => exactly **1 left click**.
  - Double pinch within window => exactly **1 right click**, **0 left clicks**.
  - Pending left click is cancelled when the second pinch starts.
  - Two pinches outside window => **2 left clicks**.
  - Hold/no-release/hand-loss/pause/startup-pinched/reacquisition do not emit
    accidental clicks.
  - Cursor-lock integration confirms left/right clicks occur at locked cursor
    position and cursor stays frozen through the pinch sequence.

## Troubleshooting

- **Camera will not open:** close Teams/Zoom/OBS and retry, or pick another
  index with `--camera 1`. Check Windows camera privacy settings.
- **Model not found:** run `python scripts/download_models.py`.
- **Cursor jitter:** lower `smoothing_min_cutoff` or raise
  `active_area_margin`/`cursor_deadzone_px` in `src/air_mouse/config.py`.
- **Cursor too slow / too twitchy:** adjust `cursor_sensitivity` (0.5-3.0) and
  smoothing values.
- **No movement with a visible hand:** confirm the preview highlights the index
  fingertip; press `P` if the HUD says `PAUSED`.
- **Left click feels delayed:** this is intentional; reduce
  `double_pinch_window_ms` (tradeoff: smaller right-click window).
- **Right click not detected:** make two clear pinch-release cycles within
  `double_pinch_window_ms` (default 400 ms). Watch HUD for
  `WAITING FOR SECOND PINCH`.
- **Clicks do not fire:** check `Pinch: OPEN` before pinching, `clicks_enabled`
  is `True`, app not paused, and cooldown/window settings.
- **Cursor stops while pinching/waiting:** expected with `pinch_lock_cursor=True`;
  HUD shows `PINCH LOCKED`.
- **Accidental clicks:** press `C` to disable clicks, lower `pinch_close_ratio`,
  raise debounce/window timing, or pause with `P`.

## Roadmap

1. Drag and drop (pinch-and-hold with cursor follow).
2. Two-finger scrolling.
3. PySide6 desktop UI (live preview, gesture toggles, sensitivity sliders).
4. Phone camera presets and auto-discovery.

## Privacy

Video is processed locally and never uploaded. The only network access is the
one-time model download in `scripts/download_models.py`.

## Maintenance

- 2026-12-17: Minor documentation refresh.
