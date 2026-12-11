"""Gesture recognition state machine.

Implemented now:
* Single pinch (thumb tip + index tip) -> one left click per pinch.
* Hysteresis, edge triggering, cooldown and startup arming prevent stray clicks.
* Point / open-palm pose helpers remain available for future milestones.

Intentionally deferred: double-pinch right click, pinch-and-hold drag and
two-finger scroll.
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


@dataclass(frozen=True)
class GestureState:
    gesture: Gesture
    pinched: bool
    pinch_ratio: float | None
    cursor: tuple[float, float] | None  # normalised index-tip position
    hand_detected: bool


class MouseControl(Protocol):
    """Minimal mouse interface required by the gesture engine (test seam)."""

    def left_click(self) -> None: ...


class GestureEngine:
    """Converts per-frame hand landmarks into high-level gesture events.

    Hysteresis: a pinch starts below ``pinch_close_ratio`` but only ends above
    the larger ``pinch_release_ratio``.  Clicks are edge triggered (open ->
    pinched) and rate limited, so holding a pinch never repeats a click.

    A click also requires one open-hand observation first.  This "arming" rule
    prevents an accidental click on startup, after a pause, or when a pinched
    hand re-enters the frame.
    """

    def __init__(
        self,
        mouse: MouseControl,
        *,
        pinch_close_ratio: float = 0.28,
        pinch_release_ratio: float = 0.45,
        click_debounce_s: float = 0.35,
        clicks_enabled: bool = False,
        clock=time.monotonic,
    ) -> None:
        if not 0.0 < pinch_close_ratio < pinch_release_ratio:
            raise ValueError("Pinch thresholds must satisfy 0 < close < release")
        if click_debounce_s < 0:
            raise ValueError("click_debounce_s must be non-negative")
        self._mouse = mouse
        self._pinch_close = float(pinch_close_ratio)
        self._pinch_release = float(pinch_release_ratio)
        self._click_debounce_s = float(click_debounce_s)
        self._clicks_enabled = bool(clicks_enabled)
        self._clock = clock
        self._pinched = False
        self._armed = False
        self._last_click_time = -math.inf

    def reset(self) -> None:
        self._pinched = False
        self._armed = False
        self._last_click_time = -math.inf

    def update(
        self,
        hand: HandObservation | None,
        frame_width: int,
        frame_height: int,
        timestamp: float | None = None,
    ) -> GestureState:
        now = self._clock() if timestamp is None else float(timestamp)

        if hand is None:
            self._pinched = False
            self._armed = False
            return GestureState(Gesture.NONE, False, None, None, False)

        points = lm.to_pixel(hand.landmarks, frame_width, frame_height)
        ratio = lm.pinch_ratio(points)

        threshold = self._pinch_release if self._pinched else self._pinch_close
        pinched_now = ratio < threshold

        triggered_click = False
        if pinched_now and not self._pinched:
            if (
                self._clicks_enabled
                and self._armed
                and now - self._last_click_time >= self._click_debounce_s
            ):
                self._mouse.left_click()
                self._last_click_time = now
                triggered_click = True
                logger.debug("Left click (pinch ratio=%.3f)", ratio)
        elif not pinched_now:
            # Require an observed open pinch before the next click can fire.
            self._armed = True
        self._pinched = pinched_now

        cursor: tuple[float, float] | None = None
        if pinched_now:
            gesture = Gesture.LEFT_CLICK if triggered_click else Gesture.NONE
        elif lm.is_open_palm(points):
            gesture = Gesture.PAUSE
        elif lm.is_pointing(points):
            gesture = Gesture.MOVE
            tip = hand.landmarks[lm.INDEX_TIP]
            cursor = (float(tip[0]), float(tip[1]))
        else:
            gesture = Gesture.NONE

        return GestureState(gesture, pinched_now, ratio, cursor, True)
