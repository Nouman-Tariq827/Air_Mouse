"""Application settings.

A frozen dataclass keeps configuration explicit, typed and side-effect free.
CLI flags create modified copies with :func:`dataclasses.replace`, which also
makes the settings trivial to construct in tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ``config.py`` lives in ``<project>/src/air_mouse``; go up three levels.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"


@dataclass(frozen=True)
class Settings:
    # Capture. ``camera_source`` accepts an index (int) or any URL/stream that
    # OpenCV can open. The URL case is the hook for future phone cameras.
    camera_source: int | str = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 60
    mirror_input: bool = True
    show_preview: bool = True

    # Hand tracking.
    model_path: Path = MODELS_DIR / "hand_landmarker.task"
    num_hands: int = 1
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Cursor mapping and smoothing.
    active_area_margin: float = 0.18
    cursor_sensitivity: float = 1.0
    smoothing_min_cutoff: float = 0.25
    smoothing_beta: float = 0.015
    smoothing_derivative_cutoff: float = 1.0
    cursor_min_move_px: float = 0.0
    cursor_deadzone_px: float = 2.5

    # Gesture thresholds (ratios are relative to the hand scale).
    # A pinch starts below close_ratio and ends above release_ratio (hysteresis).
    pinch_close_ratio: float = 0.28
    pinch_release_ratio: float = 0.45
    # Minimum time between two pinch clicks, in milliseconds.
    click_debounce_ms: int = 350
    # Max gap between first release and second pinch start to count as double.
    double_pinch_window_ms: int = 400
    # Ignore pinches shorter than this (0 keeps legacy behavior).
    min_pinch_duration_ms: int = 0
    clicks_enabled: bool = True
    # Freeze cursor movement while a pinch is active so the click lands stably.
    pinch_lock_cursor: bool = True

    # Logging.
    log_level: str = "INFO"
    log_to_file: bool = True

    def validate(self) -> None:
        if not 0.0 <= self.active_area_margin < 0.5:
            raise ValueError("active_area_margin must be in [0, 0.5)")
        if not 0.5 <= self.cursor_sensitivity <= 3.0:
            raise ValueError("cursor_sensitivity must be in [0.5, 3.0]")
        if not 0.0 < self.pinch_close_ratio < self.pinch_release_ratio:
            raise ValueError(
                "Pinch thresholds must satisfy 0 < close < release"
            )
        if self.click_debounce_ms < 0:
            raise ValueError("click_debounce_ms must be non-negative")
        if self.double_pinch_window_ms < 0:
            raise ValueError("double_pinch_window_ms must be non-negative")
        if self.min_pinch_duration_ms < 0:
            raise ValueError("min_pinch_duration_ms must be non-negative")
        if self.target_fps <= 0:
            raise ValueError("target_fps must be positive")
