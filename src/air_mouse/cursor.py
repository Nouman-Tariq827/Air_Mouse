"""Air-cursor orchestration: map, smooth and move the OS cursor.

This module composes the existing ``mapping``, ``smoothing`` and
``MouseController`` modules.  It contains no gesture or click logic, which keeps
Phase 3 cursor movement isolated and testable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from .mapping import map_normalized_to_screen
from .smoothing import OneEuroFilter


class MouseControl(Protocol):
    """Small mouse interface required by the cursor pipeline."""

    @property
    def screen_size(self) -> tuple[int, int]: ...

    def move_to(self, x: float, y: float) -> tuple[int, int] | None: ...


@dataclass(frozen=True)
class CursorUpdate:
    screen_xy: tuple[int, int] | None
    moving: bool
    status: str


class CursorMover:
    """Convert a normalised index fingertip into screen cursor movement.

    The position is mapped through the configurable active region, smoothed with
    a One Euro filter (per axis) and sent to the mouse controller.  Missing
    hands and pauses stop movement and clear filter state so the cursor does not
    jump when tracking resumes.

    ``freeze`` locks the cursor at its current screen position (used during a
    pinch so the click lands where the user aimed).  The actual lock position is
    reported immediately and filters are reset so tracking resumes smoothly when
    the freeze ends.
    """

    def __init__(
        self,
        mouse: MouseControl,
        *,
        margin: float = 0.18,
        sensitivity: float = 1.0,
        smoothing_min_cutoff: float = 1.0,
        smoothing_beta: float = 0.02,
        smoothing_derivative_cutoff: float = 1.0,
        deadzone_px: float = 0.0,
        clock=time.perf_counter,
    ) -> None:
        if not 0.0 <= margin < 0.5:
            raise ValueError("margin must be in [0, 0.5)")
        if sensitivity <= 0:
            raise ValueError("sensitivity must be positive")
        if deadzone_px < 0:
            raise ValueError("deadzone_px must be non-negative")
        self._mouse = mouse
        self._margin = float(margin)
        self._sensitivity = float(sensitivity)
        self._deadzone_px = float(deadzone_px)
        self._clock = clock
        self._filter_x = OneEuroFilter(
            smoothing_min_cutoff, smoothing_beta, smoothing_derivative_cutoff
        )
        self._filter_y = OneEuroFilter(
            smoothing_min_cutoff, smoothing_beta, smoothing_derivative_cutoff
        )
        self._last_time: float | None = None
        self._was_moving = False
        self._locked_position: tuple[int, int] | None = None
        self._resume_position: tuple[int, int] | None = None
        self._resume_frames = 0
        self._output_position: tuple[int, int] | None = None

    def reset_smoothing(self) -> None:
        self._filter_x.reset()
        self._filter_y.reset()
        self._last_time = None
        self._was_moving = False
        self._locked_position = None
        self._resume_position = None
        self._resume_frames = 0
        self._output_position = None

    @property
    def locked_position(self) -> tuple[int, int] | None:
        return self._locked_position

    def update(
        self,
        index_tip: tuple[float, float] | None,
        *,
        paused: bool = False,
        freeze: bool = False,
        timestamp: float | None = None,
    ) -> CursorUpdate:
        if paused:
            self.reset_smoothing()
            return CursorUpdate(None, False, "PAUSED")
        if index_tip is None:
            self.reset_smoothing()
            return CursorUpdate(None, False, "NO HAND")

        if freeze:
            lock = self._locked_position
            if lock is None:
                # Capture the cursor where it already is; never re-map the
                # unstable fingertip position at the moment the pinch starts.
                lock = getattr(self._mouse, "position", None)
            if lock is None:
                # No prior cursor position yet (pinch at startup): do not move.
                self._filter_x.reset()
                self._filter_y.reset()
                self._last_time = None
                self._was_moving = False
                return CursorUpdate(None, False, "PINCH LOCKED")
            self._locked_position = lock
            self._resume_position = None
            self._resume_frames = 0
            self._output_position = lock
            # Clear filter history so the next non-frozen frame resumes from the
            # locked position instead of "catching up" to post-pinch movement.
            self._filter_x.reset()
            self._filter_y.reset()
            self._last_time = None
            self._was_moving = False
            return CursorUpdate(lock, False, "PINCH LOCKED")

        if self._locked_position is not None:
            # First frame after release: resume from the locked position and
            # ease toward the new fingertip target over several frames.  This
            # avoids a visible jump caused by One Euro's speed adaptation.
            self._resume_position = self._locked_position
            self._resume_frames = 0
            self._filter_x.seed(self._locked_position[0])
            self._filter_y.seed(self._locked_position[1])
            self._last_time = None
            self._was_moving = True
            self._locked_position = None

        now = self._clock() if timestamp is None else float(timestamp)
        dt = 1.0 / 60.0 if self._last_time is None else max(now - self._last_time, 1e-3)
        self._last_time = now

        if not self._was_moving:
            # Don't carry stale filter state across pauses or lost hands.
            self._filter_x.reset()
            self._filter_y.reset()

        screen_x, screen_y = map_normalized_to_screen(
            index_tip[0],
            index_tip[1],
            *self._mouse.screen_size,
            margin=self._margin,
            sensitivity=self._sensitivity,
        )
        filtered_x = self._filter_x(screen_x, dt)
        filtered_y = self._filter_y(screen_y, dt)

        if self._resume_position is not None:
            resume_x, resume_y = self._resume_position
            next_x = resume_x + 0.12 * (filtered_x - resume_x)
            next_y = resume_y + 0.12 * (filtered_y - resume_y)
            actual = self._mouse.move_to(next_x, next_y)
            if actual is None:
                actual = (int(round(next_x)), int(round(next_y)))
            self._output_position = actual
            self._resume_position = actual
            self._resume_frames += 1
            # Keep the filter state on the real cursor path so the next frame
            # eases from where the cursor actually is.
            self._filter_x.seed(actual[0])
            self._filter_y.seed(actual[1])
            dx = filtered_x - actual[0]
            dy = filtered_y - actual[1]
            if dx * dx + dy * dy <= 1.0 or self._resume_frames >= 20:
                self._resume_position = None
            return CursorUpdate(actual, True, "ACTIVE")

        if self._output_position is not None and self._deadzone_px > 0.0:
            dx = filtered_x - self._output_position[0]
            dy = filtered_y - self._output_position[1]
            distance = (dx * dx + dy * dy) ** 0.5
            if distance < self._deadzone_px:
                # Ignore micro-jitter while staying still, but keep filter state
                # aligned so real movement starts smoothly.
                self._was_moving = True
                self._filter_x.seed(self._output_position[0])
                self._filter_y.seed(self._output_position[1])
                return CursorUpdate(self._output_position, True, "ACTIVE")

        actual = self._mouse.move_to(filtered_x, filtered_y)
        self._was_moving = True

        if actual is None:
            actual = (int(round(filtered_x)), int(round(filtered_y)))
        self._output_position = actual
        return CursorUpdate(actual, True, "ACTIVE")
