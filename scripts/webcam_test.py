"""Standalone webcam smoke test for AI Air Mouse.

Opens the selected camera, reads frames, reports resolution and measured FPS,
and optionally shows a preview or saves a snapshot.  It does not load MediaPipe
or touch the mouse, so it is safe to run before hand tracking is enabled.

Examples:
    python scripts/webcam_test.py
    python scripts/webcam_test.py --seconds 5 --no-preview
    python scripts/webcam_test.py --camera 1 --snapshot test.jpg
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2


def parse_camera(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check that a webcam works with OpenCV.")
    parser.add_argument("--camera", default="0", help="Camera index or stream URL. Default: 0")
    parser.add_argument("--width", type=int, default=640, help="Requested frame width")
    parser.add_argument("--height", type=int, default=480, help="Requested frame height")
    parser.add_argument("--fps", type=int, default=30, help="Requested capture FPS")
    parser.add_argument(
        "--seconds",
        type=float,
        default=0.0,
        help="Stop after N seconds (0 = until q/Esc in preview, 3s when headless)",
    )
    parser.add_argument("--no-preview", action="store_true", help="Do not open a preview window")
    parser.add_argument("--snapshot", type=Path, default=None, help="Save the last frame here")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    source = parse_camera(args.camera)

    if args.no_preview and args.seconds <= 0:
        args.seconds = 3.0

    use_dshow = sys.platform == "win32" and isinstance(source, int)
    backend = cv2.CAP_DSHOW if use_dshow else cv2.CAP_ANY

    capture = cv2.VideoCapture(source, backend)
    if not capture.isOpened() and use_dshow:
        capture.release()
        capture = cv2.VideoCapture(source, cv2.CAP_ANY)

    if not capture.isOpened():
        capture.release()
        print(f"ERROR: could not open camera source {source!r}.")
        print("Close other apps using the camera, check Windows privacy settings,")
        print("or try another index: python scripts/webcam_test.py --camera 1")
        return 1

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    capture.set(cv2.CAP_PROP_FPS, args.fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    reported_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    reported_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened (source={source!r}, reported {reported_width}x{reported_height})")

    show_preview = not args.no_preview
    window = "AI Air Mouse - webcam test"
    if show_preview:
        try:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        except cv2.error as exc:
            print(f"Preview unavailable ({exc}); continuing headless.")
            show_preview = False
            if args.seconds <= 0:
                args.seconds = 3.0

    frames = 0
    last_frame = None
    started = time.perf_counter()
    measured_fps = 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("ERROR: the camera stopped returning frames.")
                return 1

            frames += 1
            last_frame = frame
            elapsed = max(time.perf_counter() - started, 1e-9)
            measured_fps = frames / elapsed

            if show_preview:
                cv2.putText(
                    frame,
                    f"{frame.shape[1]}x{frame.shape[0]}  {measured_fps:5.1f} FPS  press q/Esc",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if args.seconds > 0 and elapsed >= args.seconds:
                break
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if args.snapshot is not None and last_frame is not None:
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            if cv2.imwrite(str(args.snapshot), last_frame):
                print(f"Snapshot saved: {args.snapshot}")
            else:
                print(f"WARNING: could not write snapshot to {args.snapshot}")
        capture.release()
        if show_preview:
            cv2.destroyAllWindows()

    if frames == 0:
        print("ERROR: no frames were captured.")
        return 1

    height, width = last_frame.shape[:2]
    print(
        f"OK: {frames} frames captured at {width}x{height}, "
        f"measured {measured_fps:.1f} FPS."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
