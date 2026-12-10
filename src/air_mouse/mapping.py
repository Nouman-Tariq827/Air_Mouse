"""Coordinate mapping between the camera frame and the screen."""

from __future__ import annotations


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def map_normalized_to_screen(
    nx: float,
    ny: float,
    screen_width: int,
    screen_height: int,
    margin: float = 0.0,
    sensitivity: float = 1.0,
) -> tuple[int, int]:
    """Map a normalised camera point to screen pixels.

    ``margin`` shrinks the usable part of the frame so the user can reach every
    screen edge without leaving the camera view.  For example ``margin=0.18``
    maps the frame's central 64% onto the full screen and clamps the rest.

    ``sensitivity`` scales movement around the screen centre (1.0 = 1:1 over the
    active region). Values above 1.0 make the cursor faster but reduce precision.
    """
    if not 0.0 <= margin < 0.5:
        raise ValueError("margin must be in [0, 0.5)")
    if sensitivity <= 0:
        raise ValueError("sensitivity must be positive")

    inner = 1.0 - 2.0 * margin
    rx = (_clamp(nx, margin, 1.0 - margin) - margin) / inner
    ry = (_clamp(ny, margin, 1.0 - margin) - margin) / inner

    if sensitivity != 1.0:
        rx = _clamp((rx - 0.5) * sensitivity + 0.5, 0.0, 1.0)
        ry = _clamp((ry - 0.5) * sensitivity + 0.5, 0.0, 1.0)

    max_x = max(int(screen_width) - 1, 0)
    max_y = max(int(screen_height) - 1, 0)
    x = int(round(_clamp(rx, 0.0, 1.0) * max_x))
    y = int(round(_clamp(ry, 0.0, 1.0) * max_y))
    return min(max(x, 0), max_x), min(max(y, 0), max_y)
