"""Mouse control backed by PyAutoGUI.

Only the operations needed by the current milestone are exposed.  Right click,
drag and scroll methods exist so the next gesture milestone can use them
without changing this module's interface.
"""

from __future__ import annotations

import logging

import pyautogui

logger = logging.getLogger(__name__)


class MouseController:
    """Safe wrapper around PyAutoGUI.

    ``FAILSAFE`` stays enabled: moving the physical cursor into a screen corner
    raises ``pyautogui.FailSafeException``, which the app treats as an
    emergency stop.  Small cursor jumps below ``min_move_px`` are ignored to
    avoid flooding the OS with redundant events.
    """

    def __init__(self, min_move_px: float = 1.0) -> None:
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.0
        self._min_move_px = max(0.0, float(min_move_px))
        self._last_position: tuple[int, int] | None = None
        width, height = pyautogui.size()
        self._screen_size = (int(width), int(height))
        logger.info("Mouse controller ready (screen %dx%d)", *self._screen_size)

    @property
    def screen_size(self) -> tuple[int, int]:
        return self._screen_size

    @property
    def position(self) -> tuple[int, int] | None:
        """Current OS cursor position, falling back to the last known value.

        Reading the live position is important when locking the cursor for a
        pinch: the lock must match where the click will actually land.
        """
        try:
            point = pyautogui.position()
            return int(point[0]), int(point[1])
        except Exception:
            return self._last_position

    def _clamp_to_screen(self, x: float, y: float) -> tuple[int, int]:
        """Clamp to valid pixels while avoiding PyAutoGUI's corner fail-safe.

        PyAutoGUI aborts when the cursor sits exactly in a screen corner, so we
        keep a one-pixel inset when the display is large enough.  This still
        allows reaching every edge of the usable desktop.
        """
        max_x = self._screen_size[0] - 1
        max_y = self._screen_size[1] - 1
        low_x = 1 if max_x >= 2 else 0
        low_y = 1 if max_y >= 2 else 0
        high_x = max_x - 1 if max_x >= 2 else max_x
        high_y = max_y - 1 if max_y >= 2 else max_y
        xi = min(max(int(round(x)), low_x), high_x)
        yi = min(max(int(round(y)), low_y), high_y)
        return xi, yi

    def move_to(self, x: float, y: float) -> tuple[int, int]:
        xi, yi = self._clamp_to_screen(x, y)
        if self._last_position is not None:
            dx = xi - self._last_position[0]
            dy = yi - self._last_position[1]
            if dx * dx + dy * dy < self._min_move_px * self._min_move_px:
                return self._last_position
        try:
            pyautogui.moveTo(xi, yi, duration=0.0, _pause=False)
            self._last_position = (xi, yi)
        except pyautogui.FailSafeException:
            raise
        except Exception:
            logger.exception("Failed to move the cursor to (%d, %d)", xi, yi)
            if self._last_position is None:
                self._last_position = (xi, yi)
        return self._last_position

    def left_click(self) -> None:
        self._call("click", button="left")

    def right_click(self) -> None:
        self._call("click", button="right")

    def scroll(self, clicks: int) -> None:
        """Positive ``clicks`` scroll up, negative scroll down."""
        self._call("scroll", int(clicks))

    def mouse_down(self, button: str = "left") -> None:
        self._call("mouseDown", button=button)

    def mouse_up(self, button: str = "left") -> None:
        self._call("mouseUp", button=button)

    def _call(self, name: str, *args: object, **kwargs: object) -> None:
        try:
            getattr(pyautogui, name)(*args, _pause=False, **kwargs)
        except pyautogui.FailSafeException:
            raise
        except Exception:
            logger.exception("Mouse action %s failed", name)
