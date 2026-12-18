"""Application orchestrator and CLI entry point."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import replace
from pathlib import Path

import cv2
import pyautogui

from . import __version__
from . import landmarks as lm
from .camera import OpenCVCameraSource
from .config import LOGS_DIR, Settings
from .cursor import CursorMover
from .gestures import Gesture, GestureEngine
from .hand_tracker import HandTracker
from .logging_setup import configure_logging
from .mouse_controller import MouseController
from .overlay import (
    draw_active_area,
    draw_fingertip,
    draw_hud,
    draw_landmarks,
    draw_pinch,
)

logger = logging.getLogger("air_mouse.app")

PREVIEW_WINDOW = "AI Air Mouse"


class _FpsMeter:
    """Exponentially smoothed frames-per-second estimate."""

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


class AirMouseApp:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    # ------------------------------------------------------------------ check
    def check(self) -> int:
        """Headless self-test: model, camera and inference pipeline.

        Opens no window and never controls the mouse, so it is safe to run from
        a terminal or CI to verify the installation.
        """
        settings = self.settings
        if not Path(settings.model_path).is_file():
            logger.error(
                "Model missing at %s. Run: python scripts/download_models.py",
                settings.model_path,
            )
            return 2

        frames = 0
        hands = 0
        started = time.perf_counter()
        try:
            with OpenCVCameraSource(
                settings.camera_source,
                settings.frame_width,
                settings.frame_height,
                settings.target_fps,
            ) as source:
                with HandTracker(
                    settings.model_path,
                    num_hands=settings.num_hands,
                    min_detection_confidence=settings.min_detection_confidence,
                    min_tracking_confidence=settings.min_tracking_confidence,
                ) as tracker:
                    for _ in range(30):
                        frame = source.read()
                        if frame is None:
                            continue
                        if settings.mirror_input:
                            frame = cv2.flip(frame, 1)
                        observations = tracker.process(frame)
                        frames += 1
                        hands += len(observations)
        except Exception:
            logger.exception("Self-check failed")
            return 1

        if frames == 0:
            logger.error("Self-check failed: the camera produced no frames")
            return 1

        elapsed = max(time.perf_counter() - started, 1e-6)
        logger.info(
            "Self-check OK: %d frames at %.1f FPS; a hand was detected in %d frame(s).",
            frames, frames / elapsed, hands,
        )
        if hands == 0:
            logger.info(
                "No hand was visible during the check (this is not an error). "
                "Show your hand to the camera when you start the app."
            )
        return 0

    # -------------------------------------------------------------------- run
    def run(self) -> int:
        settings = self.settings
        settings.validate()

        source = OpenCVCameraSource(
            settings.camera_source,
            settings.frame_width,
            settings.frame_height,
            settings.target_fps,
        )
        tracker: HandTracker | None = None
        preview_created = False
        fps_meter = _FpsMeter()

        try:
            source.open()
            tracker = HandTracker(
                settings.model_path,
                num_hands=settings.num_hands,
                min_detection_confidence=settings.min_detection_confidence,
                min_tracking_confidence=settings.min_tracking_confidence,
            )
            mouse = MouseController(settings.cursor_min_move_px)
            cursor = CursorMover(
                mouse,
                margin=settings.active_area_margin,
                sensitivity=settings.cursor_sensitivity,
                smoothing_min_cutoff=settings.smoothing_min_cutoff,
                smoothing_beta=settings.smoothing_beta,
                smoothing_derivative_cutoff=settings.smoothing_derivative_cutoff,
                deadzone_px=settings.cursor_deadzone_px,
            )
            gestures = GestureEngine(
                mouse,
                pinch_close_ratio=settings.pinch_close_ratio,
                pinch_release_ratio=settings.pinch_release_ratio,
                click_debounce_s=settings.click_debounce_ms / 1000.0,
                double_pinch_window_s=settings.double_pinch_window_ms / 1000.0,
                min_pinch_duration_s=settings.min_pinch_duration_ms / 1000.0,
                clicks_enabled=settings.clicks_enabled,
            )

            if settings.show_preview:
                cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
                preview_created = True

            logger.info(
                "Running. Controls: index fingertip=move, thumb+index pinch=left click, "
                "P=pause, C=toggle clicks, R=reset smoothing, Q/Esc=quit."
            )

            paused = False
            clicks_enabled = settings.clicks_enabled
            cursor_xy: tuple[int, int] | None = None
            status = "ACTIVE"

            while True:
                frame = source.read()
                if frame is None:
                    if not source.is_open:
                        raise RuntimeError("Camera stream closed unexpectedly")
                    continue

                if settings.mirror_input:
                    # Mirror first so the preview is a natural "selfie" view and
                    # horizontal hand motion matches cursor motion.
                    frame = cv2.flip(frame, 1)

                height, width = frame.shape[:2]
                observations = tracker.process(frame)
                hand = observations[0] if observations else None

                index_tip = None
                if hand is not None:
                    tip = hand.landmarks[lm.INDEX_TIP]
                    index_tip = (float(tip[0]), float(tip[1]))

                # Detect pinch/click state before moving the cursor. The click lands
                # at the stable locked position, and the cursor stays frozen
                # through both pinches and the double-pinch waiting window.
                # Pausing feeds \"no hand\" to the gesture engine, which cancels
                # any pending/incomplete gesture safely.
                gesture_state = gestures.update(
                    None if paused else hand, width, height
                )
                clicked = gesture_state.gesture is Gesture.LEFT_CLICK
                freeze = (
                    settings.pinch_lock_cursor
                    and not paused
                    and gesture_state.pinched
                )

                update = cursor.update(index_tip, paused=paused, freeze=freeze)
                if update.screen_xy is not None:
                    cursor_xy = update.screen_xy
                status = update.status

                fps = fps_meter.tick()
                if settings.show_preview:
                    draw_active_area(frame, settings.active_area_margin)
                    if hand is not None:
                        points_px = lm.to_pixel(hand.landmarks, width, height)
                        draw_landmarks(frame, points_px)
                        draw_fingertip(frame, points_px, lm.INDEX_TIP)
                        draw_pinch(frame, points_px, gesture_state.pinched)
                    draw_hud(
                        frame,
                        fps=fps,
                        hands=len(observations),
                        paused=paused,
                        cursor_xy=cursor_xy,
                        status=status,
                        pinched=gesture_state.pinched,
                        pinch_ratio=gesture_state.pinch_ratio,
                        clicked=clicked,
                        clicks_enabled=clicks_enabled,
                    )
                    cv2.imshow(PREVIEW_WINDOW, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        logger.info("Quit requested from preview window")
                        break
                    if key == ord("p"):
                        paused = not paused
                        if paused:
                            status = "PAUSED"
                            logger.info("All mouse actions paused")
                        else:
                            logger.info("Mouse actions resumed")
                    if key == ord("c"):
                        clicks_enabled = not clicks_enabled
                        gestures.clicks_enabled = clicks_enabled
                        logger.info("Clicks %s", "enabled" if clicks_enabled else "disabled")
                    if key == ord("r"):
                        cursor.reset_smoothing()
                        logger.info("Smoothing reset")

        except pyautogui.FailSafeException:
            logger.warning(
                "Emergency stop: the cursor reached a screen corner "
                "(PyAutoGUI fail-safe)."
            )
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception:
            logger.exception("Fatal error while running")
            return 1
        finally:
            source.release()
            if tracker is not None:
                tracker.close()
            if preview_created:
                cv2.destroyAllWindows()
        return 0


def _parse_camera_source(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="air-mouse",
        description="Control the mouse cursor with hand gestures from a webcam.",
    )
    parser.add_argument(
        "--camera",
        default="0",
        help="Camera index (e.g. 0) or stream URL for a phone/IP camera. Default: 0",
    )
    parser.add_argument("--no-preview", action="store_true", help="Hide the camera preview window")
    parser.add_argument("--no-mirror", action="store_true", help="Do not mirror the camera image")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a headless self-test (model + camera) and exit",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Console log verbosity. Default: INFO",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    settings = replace(
        Settings(),
        camera_source=_parse_camera_source(args.camera),
        show_preview=not args.no_preview,
        mirror_input=not args.no_mirror,
        log_level=args.log_level,
    )
    configure_logging(settings.log_level, LOGS_DIR, settings.log_to_file)

    logger.info("AI Air Mouse %s starting", __version__)
    try:
        settings.validate()
    except ValueError:
        logger.exception("Invalid configuration")
        return 2

    try:
        app = AirMouseApp(settings)
        return app.check() if args.check else app.run()
    except Exception:
        logger.exception("Fatal error")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


