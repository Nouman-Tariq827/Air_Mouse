import unittest

import numpy as np

from air_mouse import landmarks as lm
from air_mouse.cursor import CursorMover
from air_mouse.gestures import Gesture, GestureEngine
from air_mouse.hand_tracker import HandObservation

WIDTH, HEIGHT = 640, 480


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeMouse:
    def __init__(self) -> None:
        self.clicks = 0

    def left_click(self) -> None:
        self.clicks += 1


def _observation(points: dict[int, tuple[float, float]]) -> HandObservation:
    normalised = np.zeros((21, 3), dtype=np.float32)
    for index, (x, y) in points.items():
        normalised[index] = (x / WIDTH, y / HEIGHT, 0.0)
    return HandObservation(normalised, None, "Right", 0.99)


def _base() -> dict[int, tuple[float, float]]:
    return {
        lm.WRIST: (320, 420),
        lm.MIDDLE_MCP: (330, 330),
        lm.THUMB_TIP: (250, 380),
        lm.INDEX_PIP: (300, 280),
        lm.INDEX_TIP: (300, 200),
        lm.MIDDLE_PIP: (330, 280),
        lm.MIDDLE_TIP: (340, 330),
        lm.RING_PIP: (360, 290),
        lm.RING_TIP: (365, 335),
        lm.PINKY_PIP: (385, 305),
        lm.PINKY_TIP: (390, 345),
    }


def pointing_hand() -> HandObservation:
    return _observation(_base())


def open_palm_hand() -> HandObservation:
    points = _base()
    points.update(
        {
            lm.INDEX_TIP: (300, 190),
            lm.MIDDLE_TIP: (330, 190),
            lm.RING_TIP: (365, 185),
            lm.PINKY_TIP: (390, 200),
        }
    )
    return _observation(points)


def pinch_hand() -> HandObservation:
    points = _base()
    points[lm.THUMB_TIP] = (295, 205)
    return _observation(points)


class GestureEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mouse = FakeMouse()
        self.clock = FakeClock()
        self.engine = GestureEngine(
            self.mouse, click_debounce_s=0.35, clicks_enabled=True, clock=self.clock
        )

    def update(self, hand: HandObservation | None):
        return self.engine.update(hand, WIDTH, HEIGHT)

    def test_pointing_moves_cursor(self) -> None:
        state = self.update(pointing_hand())
        self.assertIs(state.gesture, Gesture.MOVE)
        self.assertIsNotNone(state.cursor)
        assert state.cursor is not None
        self.assertAlmostEqual(state.cursor[0], 300 / WIDTH, places=5)
        self.assertAlmostEqual(state.cursor[1], 200 / HEIGHT, places=5)
        self.assertEqual(self.mouse.clicks, 0)

    def test_open_palm_pauses(self) -> None:
        state = self.update(open_palm_hand())
        self.assertIs(state.gesture, Gesture.PAUSE)
        self.assertIsNone(state.cursor)
        self.assertEqual(self.mouse.clicks, 0)

    def test_pinch_emits_single_click_while_held(self) -> None:
        self.update(pointing_hand())  # arm the click detector
        first = self.update(pinch_hand())
        self.assertIs(first.gesture, Gesture.LEFT_CLICK)
        self.assertTrue(first.pinched)
        self.assertEqual(self.mouse.clicks, 1)

        # Holding well past the cooldown must not repeat the click.
        self.clock.advance(1.0)
        held = self.update(pinch_hand())
        self.assertIsNot(held.gesture, Gesture.LEFT_CLICK)
        self.assertTrue(held.pinched)
        self.assertEqual(self.mouse.clicks, 1)

    def test_release_and_repinch_after_debounce_clicks_again(self) -> None:
        self.update(pointing_hand())  # arm
        self.update(pinch_hand())
        released = self.update(pointing_hand())
        self.assertFalse(released.pinched)
        self.clock.advance(0.4)
        second = self.update(pinch_hand())
        self.assertIs(second.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(self.mouse.clicks, 2)

    def test_debounce_blocks_fast_double_pinch(self) -> None:
        self.update(pointing_hand())  # arm
        self.update(pinch_hand())
        self.update(pointing_hand())
        self.clock.advance(0.1)
        self.update(pinch_hand())
        self.assertEqual(self.mouse.clicks, 1)

    def test_cooldown_allows_click_after_it_elapses(self) -> None:
        self.update(pointing_hand())  # arm
        self.update(pinch_hand())
        self.update(pointing_hand())
        self.clock.advance(0.2)
        blocked = self.update(pinch_hand())
        self.assertTrue(blocked.pinched)
        self.assertIsNot(blocked.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(self.mouse.clicks, 1)

        self.update(pointing_hand())
        self.clock.advance(0.2)
        second = self.update(pinch_hand())
        self.assertIs(second.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(self.mouse.clicks, 2)

    def test_hysteresis_keeps_pinch_alive_in_release_band(self) -> None:
        self.update(pointing_hand())  # arm
        self.update(pinch_hand())
        # Move the thumb just outside the close threshold (ratio ~0.35) but
        # inside the release threshold; the engine must keep the pinch state.
        points = _base()
        points[lm.THUMB_TIP] = (270, 210)
        state = self.update(_observation(points))
        self.assertTrue(state.pinched)
        self.assertEqual(self.mouse.clicks, 1)

    def test_startup_pinch_does_not_click(self) -> None:
        # The first observed pose is already pinched: no OPEN -> PINCHED edge
        # has been seen, so startup must not click.
        startup = self.update(pinch_hand())
        self.assertTrue(startup.pinched)
        self.assertIs(startup.gesture, Gesture.NONE)
        self.assertEqual(self.mouse.clicks, 0)

        self.update(pointing_hand())  # release arms the next pinch
        clicked = self.update(pinch_hand())
        self.assertIs(clicked.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(self.mouse.clicks, 1)

    def test_hand_loss_disarms_until_open(self) -> None:
        self.update(pointing_hand())  # arm
        self.update(pinch_hand())
        self.assertEqual(self.mouse.clicks, 1)

        self.clock.advance(0.4)
        self.update(None)  # hand disappears
        reacquired = self.update(pinch_hand())
        self.assertTrue(reacquired.pinched)
        self.assertIsNot(reacquired.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(self.mouse.clicks, 1)

        self.update(pointing_hand())  # open again, re-arm
        clicked = self.update(pinch_hand())
        self.assertIs(clicked.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(self.mouse.clicks, 2)

    def test_missing_hand_resets_state(self) -> None:
        self.update(pointing_hand())  # arm
        self.update(pinch_hand())
        state = self.update(None)
        self.assertFalse(state.hand_detected)
        self.assertFalse(state.pinched)
        self.assertIs(state.gesture, Gesture.NONE)
        self.assertEqual(self.mouse.clicks, 1)

    def test_unknown_pose_does_nothing(self) -> None:
        points = _base()
        points[lm.INDEX_TIP] = (300, 335)  # index folded too
        state = self.update(_observation(points))
        self.assertIs(state.gesture, Gesture.NONE)

    def test_invalid_thresholds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GestureEngine(self.mouse, pinch_close_ratio=0.5, pinch_release_ratio=0.3)

    def test_clicks_disabled_never_calls_mouse(self) -> None:
        engine = GestureEngine(
            self.mouse, click_debounce_s=0.0, clicks_enabled=False, clock=self.clock
        )
        engine.update(pointing_hand(), WIDTH, HEIGHT)  # even when armed
        state = engine.update(pinch_hand(), WIDTH, HEIGHT)
        self.assertTrue(state.pinched)
        self.assertIs(state.gesture, Gesture.NONE)
        self.assertEqual(self.mouse.clicks, 0)


class IntegratedFakeMouse:
    screen_size = (1920, 1080)

    def __init__(self) -> None:
        self.moves: list[tuple[int, int]] = []
        self.clicks = 0
        self.click_positions: list[tuple[int, int] | None] = []
        self._position: tuple[int, int] | None = None

    @property
    def position(self) -> tuple[int, int] | None:
        return self._position

    def left_click(self) -> None:
        self.clicks += 1
        self.click_positions.append(self._position)

    def move_to(self, x: float, y: float) -> tuple[int, int]:
        point = (int(round(x)), int(round(y)))
        self.moves.append(point)
        self._position = point
        return point


class PinchWithCursorTests(unittest.TestCase):
    """Pinch clicking locks the cursor at its pre-pinch position."""

    def test_click_and_lock_use_pre_pinch_cursor_position(self) -> None:
        mouse = IntegratedFakeMouse()
        clock = FakeClock()
        cursor = CursorMover(mouse, margin=0.18, clock=clock)
        engine = GestureEngine(mouse, clicks_enabled=True, clock=clock)

        pointing = pointing_hand()
        tip = pointing.landmarks[lm.INDEX_TIP]
        cursor.update((float(tip[0]), float(tip[1])))
        engine.update(pointing, WIDTH, HEIGHT)
        lock = mouse.position
        self.assertIsNotNone(lock)

        pinched = pinch_hand()
        pinched.landmarks[lm.THUMB_TIP] = (330 / WIDTH, 210 / HEIGHT, 0.0)
        pinched.landmarks[lm.INDEX_TIP] = (325 / WIDTH, 215 / HEIGHT, 0.0)
        pinch_tip = pinched.landmarks[lm.INDEX_TIP]

        state = engine.update(pinched, WIDTH, HEIGHT)
        update = cursor.update(
            (float(pinch_tip[0]), float(pinch_tip[1])), freeze=True
        )

        self.assertIs(state.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(mouse.clicks, 1)
        self.assertEqual(mouse.click_positions, [lock])
        self.assertFalse(update.moving)
        self.assertEqual(update.screen_xy, lock)
        self.assertEqual(update.status, "PINCH LOCKED")
        move_count = len(mouse.moves)

        clock.advance(1.0)
        held = engine.update(pinched, WIDTH, HEIGHT)
        held_cursor = cursor.update(
            (float(pinch_tip[0]), float(pinch_tip[1])), freeze=True
        )
        self.assertIsNot(held.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(mouse.clicks, 1)
        self.assertEqual(held_cursor.screen_xy, lock)
        self.assertEqual(len(mouse.moves), move_count)

        released = engine.update(pointing, WIDTH, HEIGHT)
        self.assertFalse(released.pinched)
        resumed = cursor.update((float(tip[0]), float(tip[1])))
        self.assertTrue(resumed.moving)
        self.assertEqual(resumed.status, "ACTIVE")


if __name__ == "__main__":
    unittest.main()
