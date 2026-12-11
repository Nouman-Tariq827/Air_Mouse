"""Signal smoothing used to remove per-frame hand-tracking jitter."""

from __future__ import annotations

import math


class LowPassFilter:
    """Exponential moving average that can be reset."""

    def __init__(self) -> None:
        self._value: float | None = None

    def reset(self) -> None:
        self._value = None

    def __call__(self, value: float, alpha: float) -> float:
        if self._value is None:
            self._value = float(value)
        else:
            self._value = alpha * value + (1.0 - alpha) * self._value
        return self._value


def _alpha(cutoff_hz: float, dt: float) -> float:
    """Convert a cutoff frequency to a low-pass coefficient."""
    cutoff_hz = max(cutoff_hz, 1e-6)
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """1€ filter (Casiez et al. 2012).

    Chosen over a fixed EMA because it adapts to speed: slow hand movements are
    smoothed aggressively (no cursor jitter) while fast movements keep low
    latency (the cursor does not feel laggy).  It needs only the minimum cutoff
    and a speed coefficient, so it adds no third-party dependency.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        derivative_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0 or derivative_cutoff <= 0:
            raise ValueError("Cutoff frequencies must be positive")
        if beta < 0:
            raise ValueError("beta must be non-negative")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.derivative_cutoff = float(derivative_cutoff)
        self._x_filter = LowPassFilter()
        self._dx_filter = LowPassFilter()
        self._previous: float | None = None

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._previous = None

    def seed(self, value: float) -> None:
        """Set an initial value without requiring a dt sample.

        Used when cursor tracking resumes from a known position (e.g. after a
        pinch lock) so the next measurement is smoothed from that position rather
        than jumping.
        """
        value = float(value)
        self._x_filter.reset()
        self._dx_filter.reset()
        self._x_filter(value, 1.0)
        self._previous = value

    def __call__(self, value: float, dt: float) -> float:
        value = float(value)
        if dt <= 0:
            dt = 1.0 / 60.0
        if self._previous is None:
            self._previous = value
            return self._x_filter(value, 1.0)

        raw_derivative = (value - self._previous) / dt
        derivative = self._dx_filter(raw_derivative, _alpha(self.derivative_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(derivative)
        smoothed = self._x_filter(value, _alpha(cutoff, dt))
        self._previous = value
        return smoothed
