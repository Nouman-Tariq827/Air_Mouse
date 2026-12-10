"""Standalone real-time hand-tracking validation for AI Air Mouse.

Opens the webcam, runs the *existing* :class:`air_mouse.hand_tracker.HandTracker`,
draws all 21 landmarks and their connections, shows FPS and detection status,
and exits cleanly on Q/Esc.  It deliberately does not import the gesture engine
or any mouse-control module, so it cannot move the cursor or click.

Modes:
  * Live webcam preview (default)
  * Headless webcam run with a time limit (``--no-preview``)
  * Still-image validation and optional annotated output (``--image``)
  * Still-image inference benchmark (``--image ... --benchmark N``)
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from air_mouse import landmarks as lm  # noqa: E402
from air_mouse.camera import OpenCVCameraSource  # noqa: E402
from air_mouse.config import Settings  # noqa: E402
from air_mouse.hand_tracker import HandObservation, HandTracker  # noqa: E402
from air_mouse.overlay import draw_landmarks  # noqa: E402

WINDOW = "AI Air Mouse - hand tracking test"
_NO_HAND_COLOR = (0, 165, 255)  # orange
_HAND_COLOR = (0, 255, 0)


class _FpsMeter:
    """Small exponentially smoothed FPS estimate for the test HUD."""

    def __init__(self) -> None:
        self._last: float | None = None
        self._fps = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is not None:
            delta = now - self._last
            if delta > 0:
                instant = 1.0 / delta
                self._fps = instant if self._fps == 0.0 else 0.9 * self._fps + 0.1 * instant
        self._last = now
        return self._fps


def _parse_camera(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def _draw_status(
    frame,
    *,
    fps: float,
    hand_count: int,
    max_hands: int,
    model_name: str,
) -> None:
    height, width = frame.shape[:2]
    lines = [
        "AI Air Mouse - hand tracking test",
        f"FPS: {fps:5.1f}",
        f"Hands: {hand_count}/{max_hands}",
        "Status: DETECTED" if hand_count else "Status: no hand",
        f"Landmarks: {hand_count * 21} ({hand_count} x 21)",
        f"Frame: {width}x{height}",
        f"Model: {model_name}",
        "Press Q or Esc to quit",
    ]
    line_height = 22
    box_height = line_height * len(lines) + 16
    background = frame.copy()
    cv2.rectangle(background, (8, 8), (360, 16 + box_height), (0, 0, 0), -1)
    cv2.addWeighted(background, 0.6, frame, 0.4, 0, frame)

    color = _HAND_COLOR if hand_count else _NO_HAND_COLOR
    for index, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (16, 30 + index * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def _draw_observations(
    frame,
    observations: list[HandObservation],
    *,
    fps: float,
    max_hands: int,
    model_name: str,
) -> None:
    height, width = frame.shape[:2]
    for index, observation in enumerate(observations):
        pixels = lm.to_pixel(observation.landmarks, width, height)
        draw_landmarks(frame, pixels)
        wrist_x = int(pixels[lm.WRIST][0])
        wrist_y = int(pixels[lm.WRIST][1])
        label = f"#{index} {observation.handedness} {observation.score:.2f}"
        cv2.putText(
            frame,
            label,
            (max(wrist_x - 40, 4), max(wrist_y + 24, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    _draw_status(
        frame,
        fps=fps,
        hand_count=len(observations),
        max_hands=max_hands,
        model_name=model_name,
    )


def _build_tracker(args: argparse.Namespace) -> HandTracker:
    defaults = Settings()
    return HandTracker(
        args.model,
        num_hands=args.max_hands,
        min_detection_confidence=defaults.min_detection_confidence,
        min_tracking_confidence=defaults.min_tracking_confidence,
    )


def run_image(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.image))
    if image is None:
        print(f"ERROR: could not read image {args.image}")
        return 1

    print(f"Image: {args.image} ({image.shape[1]}x{image.shape[0]})")
    print(f"Model: {args.model}")
    try:
        tracker = _build_tracker(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    try:
        started = time.perf_counter()
        timestamp_ms = 1000
        observations = tracker.process(image, timestamp_ms=timestamp_ms)
        first_elapsed = time.perf_counter() - started
        inference_fps = 1.0 / first_elapsed if first_elapsed > 0 else 0.0
        print(
            f"First inference: {first_elapsed * 1000:.1f} ms, "
            f"hands detected: {len(observations)}"
        )
        for index, observation in enumerate(observations):
            print(
                f"  hand #{index}: landmarks={observation.landmarks.shape}, "
                f"handedness={observation.handedness}, score={observation.score:.3f}"
            )

        if args.benchmark > 0:
            started = time.perf_counter()
            for _ in range(args.benchmark):
                timestamp_ms += 33
                tracker.process(image, timestamp_ms=timestamp_ms)
            elapsed = max(time.perf_counter() - started, 1e-9)
            inference_fps = args.benchmark / elapsed
            print(
                f"Benchmark: {args.benchmark} inferences in {elapsed:.3f}s "
                f"= {inference_fps:.1f} FPS"
            )
    finally:
        tracker.close()

    annotated = image.copy()
    _draw_observations(
        annotated,
        observations,
        fps=inference_fps,
        max_hands=args.max_hands,
        model_name=args.model.name,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if cv2.imwrite(str(args.output), annotated):
            print(f"Annotated image saved: {args.output}")
        else:
            print(f"WARNING: could not write annotated image to {args.output}")

    if not observations:
        print("No hand detected in the image.")
        return 1 if args.require_hand else 0
    print(f"OK: drew {len(observations) * 21} landmarks on {len(observations)} hand(s).")
    return 0


def run_camera(args: argparse.Namespace) -> int:
    source = OpenCVCameraSource(
        _parse_camera(args.camera), args.width, args.height, args.fps
    )
    tracker: HandTracker | None = None
    preview_created = False
    fps_meter = _FpsMeter()
    show_preview = not args.no_preview

    if not show_preview and args.seconds <= 0:
        args.seconds = 5.0

    frames = 0
    frames_with_hand = 0
    max_hands_seen = 0
    last_annotated = None
    started = 0.0
    loop_elapsed = 0.0

    try:
        source.open()
        tracker = _build_tracker(args)
        if show_preview:
            try:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                preview_created = True
                print("Press Q or Esc in the preview window to quit.")
            except cv2.error as exc:
                print(f"Preview unavailable ({exc}); running headless.")
                show_preview = False
                if args.seconds <= 0:
                    args.seconds = 5.0

        started = time.perf_counter()
        while True:
            frame = source.read()
            if frame is None:
                if not source.is_open:
                    raise RuntimeError("Camera stream closed unexpectedly")
                continue

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            observations = tracker.process(frame)
            frames += 1
            if observations:
                frames_with_hand += 1
                max_hands_seen = max(max_hands_seen, len(observations))

            fps = fps_meter.tick()
            elapsed = max(time.perf_counter() - started, 1e-9)

            if show_preview or args.snapshot is not None:
                _draw_observations(
                    frame,
                    observations,
                    fps=fps,
                    max_hands=args.max_hands,
                    model_name=args.model.name,
                )
                last_annotated = frame.copy()

            if show_preview:
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("Quit requested from preview window.")
                    break

            if args.seconds > 0 and elapsed >= args.seconds:
                break

        # Measure before cleanup so FPS is not diluted by teardown time.
        loop_elapsed = max(time.perf_counter() - started, 1e-9)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        loop_elapsed = max(time.perf_counter() - started, 1e-9)
    except Exception as exc:
        print(f"ERROR: {exc}")
        traceback.print_exc()
        return 1
    finally:
        if args.snapshot is not None and last_annotated is not None:
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            if cv2.imwrite(str(args.snapshot), last_annotated):
                print(f"Snapshot saved: {args.snapshot}")
            else:
                print(f"WARNING: could not write snapshot to {args.snapshot}")
        source.release()
        if tracker is not None:
            tracker.close()
        if preview_created:
            cv2.destroyAllWindows()

    if frames == 0:
        print("ERROR: no frames were captured.")
        return 1

    elapsed = loop_elapsed if loop_elapsed > 0 else max(time.perf_counter() - started, 1e-9)
    print(
        f"Summary: {frames} frames in {elapsed:.2f}s "
        f"({frames / elapsed:.1f} FPS); hand detected in {frames_with_hand} frame(s); "
        f"max simultaneous hands: {max_hands_seen}."
    )
    if frames_with_hand == 0:
        print("No hand was visible during this run (not an error).")
        if args.require_hand:
            print("FAILED: --require-hand was set.")
            return 1
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    defaults = Settings()
    parser = argparse.ArgumentParser(
        description="Validate real-time hand tracking without controlling the mouse."
    )
    parser.add_argument("--camera", default="0", help="Camera index or stream URL. Default: 0")
    parser.add_argument(
        "--model", type=Path, default=defaults.model_path, help="Path to hand_landmarker.task"
    )
    parser.add_argument("--max-hands", type=int, default=2, help="Maximum hands to detect. Default: 2")
    parser.add_argument("--width", type=int, default=640, help="Requested frame width")
    parser.add_argument("--height", type=int, default=480, help="Requested frame height")
    parser.add_argument("--fps", type=int, default=30, help="Requested capture FPS")
    parser.add_argument("--no-preview", action="store_true", help="Run headless (preview disabled)")
    parser.add_argument("--no-mirror", action="store_true", help="Do not mirror the camera image")
    parser.add_argument(
        "--seconds",
        type=float,
        default=0.0,
        help="Stop after N seconds (0 = until Q in preview, 5s headless)",
    )
    parser.add_argument("--image", type=Path, default=None, help="Validate a still image instead of a webcam")
    parser.add_argument("--output", type=Path, default=None, help="Write the annotated still image here")
    parser.add_argument("--snapshot", type=Path, default=None, help="Save the last annotated webcam frame")
    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        metavar="N",
        help="With --image, run N timed inferences and report FPS",
    )
    parser.add_argument(
        "--require-hand",
        action="store_true",
        help="Exit non-zero if no hand is detected (useful for CI)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.max_hands < 1:
        print("ERROR: --max-hands must be >= 1")
        return 2
    if args.image is not None:
        return run_image(args)
    return run_camera(args)


if __name__ == "__main__":
    raise SystemExit(main())
