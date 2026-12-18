"""Gesture recognition state machine.

Implemented now:
* Single pinch (thumb tip + index tip) followed by release -> one left click.
  The left click fires after the double-pinch window expires so a second pinch
  can cancel it.
* Double pinch (two quick pinches with a release between them) -> one right
  click.  The second pinch cancels the pending left click.
* Hysteresis, edge triggering, cooldown, minimum pinch duration and startup
  arming prevent stray clicks.
* Point / open-palm pose helpers remain available for future milestones.

Intentionally deferred: pinch-and-hold drag and two-finger scroll.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from . import landmarks as lm
from .hand_tracker import HandObservation

logger = logging.getLogger(__name__)


class Gesture(str, Enum):
    NONE = "none"
    MOVE = "move"
    PAUSE = "pause"
    LEFT_CLICK = "left_click"
    RIGHT_CLICK = "right_click"


class GesturePhase(str, Enum):
    IDLE = "idle"
    FIRST_PINCH = "first_pinch"
    WAITING_FOR_SECOND_PINCH = "waiting_for_second_pinch"
    SECOND_PINCH = "second_pinch"


@dataclass(frozen=True)
class GestureState:
    gesture: Gesture
    pinched: bool
    pinch_ratio: float | None
    cursor: tuple[float, float] | None  # normalised index-tip position
    hand_detected: bool
    phase: GesturePhase = GesturePhase.IDLE
    lock_cursor: bool = False
    pending_left_click: bool = False
    double_pinch_remaining_s: float | None = None


class MouseControl(Protocol):
    """Minimal mouse interface required by the gesture engine (test seam)."""

    def left_click(self) -> None: ...

    def right_click(self) -> None: ...


class GestureEngine:
    """Converts per-frame hand landmarks into high-level gesture events.

    State machine (single/double pinch):

        IDLE
          | pinch start (armed)
        FIRST_PINCH
          | pinch release (held >= min duration)
        WAITING_FOR_SECOND_PINCH   (left click pending, cursor locked)
          | timeout -> emit LEFT CLICK -> IDLE
          | pinch start before timeout -> cancel pending left -> SECOND_PINCH
        SECOND_PINCH
          | pinch release (held >= min duration) -> emit RIGHT CLICK -> IDLE
          | pinch release (too short) -> restore pending left if still valid

    Safety rules:
    - Pinch start is edge-triggered by hysteresis (close/release ratios).
    - A pinch counts only after it has been held for ``min_pinch_duration_s``.
    - Startup/reacquisition while already pinched is ignored until an open frame
      is observed (arming).
    - Hand loss, pause (fed as no-hand) and reset cancel incomplete sequences and
      never emit clicks.
    - Cooldown blocks new click actions after a completed click.
    """

    def __init__(
        self,
        mouse: MouseControl,
        *,
        pinch_close_ratio: float = 0.28,
        pinch_release_ratio: float = 0.45,
        click_debounce_s: float = 0.35,
        double_pinch_window_s: float = 0.40,
        min_pinch_duration_s: float = 0.0,
        clicks_enabled: bool = False,
        clock=time.monotonic,
    ) -> None:
        if not 0.0 < pinch_close_ratio < pinch_release_ratio:
            raise ValueError("Pinch thresholds must satisfy 0 < close < release")
        if click_debounce_s < 0:
            raise ValueError("click_debounce_s must be non-negative")
        if double_pinch_window_s < 0:
            raise ValueError("double_pinch_window_s must be non-negative")
        if min_pinch_duration_s < 0:
            raise ValueError("min_pinch_duration_s must be non-negative")
        self._mouse = mouse
        self._pinch_close = float(pinch_close_ratio)
        self._pinch_release = float(pinch_release_ratio)
        self._click_debounce_s = float(click_debounce_s)
        self._double_pinch_window_s = float(double_pinch_window_s)
        self._min_pinch_duration_s = float(min_pinch_duration_s)
        self._clicks_enabled = bool(clicks_enabled)
        self._clock = clock
        self._phase = GesturePhase.IDLE
        self._pinched = False
        self._armed = False
        self._last_click_time = -math.inf
        self._pinch_started_at: float | None = None
        self._pending_left_deadline: float | None = None
        self._saved_pending_left_deadline: float | None = None

    def reset(self) -> None:
        self._phase = GesturePhase.IDLE
        self._pinched = False
        self._armed = False
        self._last_click_time = -math.inf
        self._pinch_started_at = None
        self._pending_left_deadline = None
        self._saved_pending_left_deadline = None

    @property
    def clicks_enabled(self) -> bool:
        return self._clicks_enabled

    @clicks_enabled.setter
    def clicks_enabled(self, enabled: bool) -> None:
        was_enabled = self._clicks_enabled
        self._clicks_enabled = bool(enabled)
        if self._clicks_enabled and not was_enabled:
            self._last_click_time = -math.inf

    def _cancel_sequence(self) -> None:
        self._phase = GesturePhase.IDLE
        self._pinched = False
        self._pinch_started_at = None
        self._pending_left_deadline = None
        self._saved_pending_left_deadline = None

    def _can_click(self, now: float) -> bool:
        return self._clicks_enabled and now - self._last_click_time >= self._click_debounce_s

    def update(
        self,
        hand: HandObservation | None,
        frame_width: int,
        frame_height: int,
        timestamp: float | None = None,
    ) -> GestureState:
        now = self._clock() if timestamp is None else float(timestamp)

        if hand is None:
            # Hand loss / pause cancels incomplete sequences safely. Never emit.
            self._armed = False
            self._cancel_sequence()
            return GestureState(Gesture.NONE, False, None, None, False, self._phase, False, False, None)

        points = lm.to_pixel(hand.landmarks, frame_width, frame_height)
        ratio = lm.pinch_ratio(points)

        threshold = self._pinch_release if self._pinched else self._pinch_close
        pinched_now = ratio < threshold
        started = pinched_now and not self._pinched
        released = (not pinched_now) and self._pinched

        action = Gesture.NONE

        # 1) Timeout: pending left click fires only after the double-pinch window.
        if (
            self._phase is GesturePhase.WAITING_FOR_SECOND_PINCH
            and self._pending_left_deadline is not None
            and now >= self._pending_left_deadline
        ):
            if self._can_click(now):
                self._mouse.left_click()
                self._last_click_time = now
                action = Gesture.LEFT_CLICK
                logger.debug("Left click (pending timeout, ratio=%.3f)", ratio)
            # Sequence consumed whether clicked or suppressed by cooldown/disabled.
            self._phase = GesturePhase.IDLE
            self._pending_left_deadline = None
            self._saved_pending_left_deadline = None
            # If a pinch also started on this exact expired frame, do not treat it
            # as a second pinch; require a fresh release/start sequence.

        # 2) Pinch start edge.
        if started:
            if self._phase is GesturePhase.WAITING_FOR_SECOND_PINCH and self._pending_left_deadline is not None:
                # Second pinch before timeout cancels pending left click.
                self._saved_pending_left_deadline = self._pending_left_deadline
                self._pending_left_deadline = None
                if self._armed:
                    self._phase = GesturePhase.SECOND_PINCH
                    self._pinch_started_at = now
                else:
                    self._phase = GesturePhase.IDLE
                    self._saved_pending_left_deadline = None
            elif self._phase is GesturePhase.IDLE:
                if self._armed and action is Gesture.NONE:
                    self._phase = GesturePhase.FIRST_PINCH
                    self._pinch_started_at = now
                # If not armed, or we just emitted a timeout click on this same
                # frame, ignore this start and wait for a clean open->pinch.
            else:
                # Already in a pinch phase; keep safe.
                self._pinch_started_at = now

        # 3) Pinch release edge.
        if released:
            held_s = 0.0 if self._pinch_started_at is None else max(0.0, now - self._pinch_started_at)
            long_enough = held_s >= self._min_pinch_duration_s
            if self._phase is GesturePhase.FIRST_PINCH:
                if long_enough:
                    self._phase = GesturePhase.WAITING_FOR_SECOND_PINCH
                    self._pending_left_deadline = now + self._double_pinch_window_s
                else:
                    self._phase = GesturePhase.IDLE
                    self._pending_left_deadline = None
                self._pinch_started_at = None
            elif self._phase is GesturePhase.SECOND_PINCH:
                if long_enough and self._can_click(now):
                    self._mouse.right_click()
                    self._last_click_time = now
                    action = Gesture.RIGHT_CLICK
                    logger.debug("Right click (double pinch, ratio=%.3f)", ratio)
                    self._phase = GesturePhase.IDLE
                    self._pending_left_deadline = None
                    self._saved_pending_left_deadline = None
                elif not long_enough:
                    # Too-short pinch: restore pending left click if still valid.
                    deadline = self._saved_pending_left_deadline
                    if deadline is not None and now < deadline:
                        self._phase = GesturePhase.WAITING_FOR_SECOND_PINCH
                        self._pending_left_deadline = deadline
                    else:
                        # Window already expired; emit left click now if allowed.
                        if deadline is not None and self._can_click(now) and action is Gesture.NONE:
                            self._mouse.left_click()
                            self._last_click_time = now
                            action = Gesture.LEFT_CLICK
                        self._phase = GesturePhase.IDLE
                        self._pending_left_deadline = None
                    self._saved_pending_left_deadline = None
                else:
                    # Long enough but click suppressed by cooldown/disabled.
                    self._phase = GesturePhase.IDLE
                    self._pending_left_deadline = None
                    self._saved_pending_left_deadline = None
                self._pinch_started_at = None
            else:
                self._pinch_started_at = None

        # 4) Arming: an observed open frame enables future pinch starts.
        if not pinched_now:
            self._armed = True

        self._pinched = pinched_now

        # 5) Compute cursor/move intent (only when not in an active pinch sequence).
        cursor: tuple[float, float] | None = None
        gesture = action
        if gesture is Gesture.NONE:
            if pinched_now:
                gesture = Gesture.NONE
            elif self._phase is GesturePhase.WAITING_FOR_SECOND_PINCH:
                gesture = Gesture.NONE
            elif lm.is_open_palm(points):
                gesture = Gesture.PAUSE
            elif lm.is_pointing(points):
                gesture = Gesture.MOVE
                tip = hand.landmarks[lm.INDEX_TIP]
                cursor = (float(tip[0]), float(tip[1]))
            else:
                gesture = Gesture.NONE

        pending = self._phase is GesturePhase.WAITING_FOR_SECOND_PINCH and self._pending_left_deadline is not None
        remaining = None
        if pending and self._pending_left_deadline is not None:
            remaining = max(0.0, self._pending_left_deadline - now)
        lock_cursor = self._phase in (
            GesturePhase.FIRST_PINCH,
            GesturePhase.WAITING_FOR_SECOND_PINCH,
            GesturePhase.SECOND_PINCH,
        )

        return GestureState(
            gesture=gesture,
            pinched=pinched_now,
            pinch_ratio=ratio,
            cursor=cursor,
            hand_detected=True,
            phase=self._phase,
            lock_cursor=lock_cursor,
            pending_left_click=pending,
            double_pinch_remaining_s=remaining,
        )
