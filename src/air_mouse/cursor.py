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
        clock=time.perf_counter,
    ) -> None:
        if not 0.0 <= margin < 0.5:
            raise ValueError("margin must be in [0, 0.5)")
        if sensitivity <= 0:
            raise ValueError("sensitivity must be positive")
        self._mouse = mouse
        self._margin = float(margin)
        self._sensitivity = float(sensitivity)
        self._clock = clock
        self._filter_x = OneEuroFilter(
            smoothing_min_cutoff, smoothing_beta, smoothing_derivative_cutoff
        )
        self._filter_y = OneEuroFilter(
            smoothing_min_cutoff, smoothing_beta, smoothing_derivative_cutoff
        )
        self._last_time: float | None = None
        self._was_moving = False

    def reset_smoothing(self) -> None:
        self._filter_x.reset()
        self._filter_y.reset()
        self._last_time = None
        self._was_moving = False

    def update(
        self,
        index_tip: tuple[float, float] | None,
        *,
        paused: bool = False,
        timestamp: float | None = None,
    ) -> CursorUpdate:
        if paused:
            self.reset_smoothing()
            return CursorUpdate(None, False, "PAUSED")
        if index_tip is None:
            self.reset_smoothing()
            return CursorUpdate(None, False, "NO HAND")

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
        actual = self._mouse.move_to(filtered_x, filtered_y)
        self._was_moving = True

        if actual is None:
            actual = (int(round(filtered_x)), int(round(filtered_y)))
        return CursorUpdate(actual, True, "ACTIVE")
