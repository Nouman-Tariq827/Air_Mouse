import unittest

import numpy as np

from air_mouse import landmarks as lm
from air_mouse.cursor import CursorMover
from air_mouse.gestures import Gesture, GestureEngine, GesturePhase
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
        self.left_clicks = 0
        self.right_clicks = 0
        self.actions: list[str] = []

    def left_click(self) -> None:
        self.left_clicks += 1
        self.actions.append("left")

    def right_click(self) -> None:
        self.right_clicks += 1
        self.actions.append("right")

    @property
    def clicks(self) -> int:
        # Back-compat name used by older tests; counts left clicks.
        return self.left_clicks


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
            self.mouse,
            click_debounce_s=0.35,
            double_pinch_window_s=0.40,
            clicks_enabled=True,
            clock=self.clock,
        )

    def update(self, hand: HandObservation | None):
        return self.engine.update(hand, WIDTH, HEIGHT)

    def release_and_wait(self, hand: HandObservation | None = None):
        hand = pointing_hand() if hand is None else hand
        self.update(hand)
        self.clock.advance(0.41)
        return self.update(hand)

    def test_pointing_moves_cursor(self) -> None:
        state = self.update(pointing_hand())
        self.assertIs(state.gesture, Gesture.MOVE)
        self.assertIsNotNone(state.cursor)
        assert state.cursor is not None
        self.assertAlmostEqual(state.cursor[0], 300 / WIDTH, places=5)
        self.assertAlmostEqual(state.cursor[1], 200 / HEIGHT, places=5)
        self.assertEqual(self.mouse.actions, [])

    def test_open_palm_pauses(self) -> None:
        state = self.update(open_palm_hand())
        self.assertIs(state.gesture, Gesture.PAUSE)
        self.assertIsNone(state.cursor)
        self.assertEqual(self.mouse.actions, [])

    def test_single_pinch_produces_one_left_click_after_timeout(self) -> None:
        self.update(pointing_hand())  # arm
        first = self.update(pinch_hand())
        self.assertIs(first.gesture, Gesture.NONE)
        self.assertTrue(first.pinched)
        self.assertTrue(first.lock_cursor)
        self.assertEqual(self.mouse.actions, [])

        released = self.update(pointing_hand())
        self.assertFalse(released.pinched)
        self.assertTrue(released.pending_left_click)
        self.assertTrue(released.lock_cursor)
        self.assertIs(released.phase, GesturePhase.WAITING_FOR_SECOND_PINCH)
        self.assertEqual(self.mouse.actions, [])

        self.clock.advance(0.2)
        still_waiting = self.update(pointing_hand())
        self.assertTrue(still_waiting.pending_left_click)
        self.assertEqual(self.mouse.actions, [])

        self.clock.advance(0.21)
        fired = self.update(pointing_hand())
        self.assertIs(fired.gesture, Gesture.LEFT_CLICK)
        self.assertFalse(fired.pending_left_click)
        self.assertFalse(fired.lock_cursor)
        self.assertEqual(self.mouse.actions, ["left"])

    def test_holding_pinch_does_not_repeat_actions(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.clock.advance(1.0)
        held = self.update(pinch_hand())
        self.assertIsNot(held.gesture, Gesture.LEFT_CLICK)
        self.assertTrue(held.pinched)
        self.assertEqual(self.mouse.actions, [])
        # release then timeout gives exactly one click
        self.release_and_wait()
        self.assertEqual(self.mouse.actions, ["left"])

    def test_double_pinch_produces_one_right_click(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.update(pointing_hand())  # first release -> pending left
        self.clock.advance(0.15)
        second = self.update(pinch_hand())  # cancels pending left
        self.assertTrue(second.pending_left_click is False)
        self.assertIs(second.phase, GesturePhase.SECOND_PINCH)
        self.assertEqual(self.mouse.actions, [])

        released = self.update(pointing_hand())
        self.assertIs(released.gesture, Gesture.RIGHT_CLICK)
        self.assertEqual(self.mouse.actions, ["right"])
        self.assertFalse(released.pending_left_click)

        # wait past window: no stray left click
        self.clock.advance(0.5)
        self.update(pointing_hand())
        self.assertEqual(self.mouse.actions, ["right"])

    def test_double_pinch_does_not_produce_left_clicks(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.update(pointing_hand())
        self.clock.advance(0.1)
        self.update(pinch_hand())
        self.update(pointing_hand())
        self.clock.advance(1.0)
        self.update(pointing_hand())
        self.assertEqual(self.mouse.left_clicks, 0)
        self.assertEqual(self.mouse.right_clicks, 1)

    def test_two_pinches_outside_window_produce_two_left_clicks(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.release_and_wait()  # first left
        self.assertEqual(self.mouse.actions, ["left"])

        self.clock.advance(0.4)  # cooldown elapsed
        self.update(pinch_hand())
        self.release_and_wait()  # second left
        self.assertEqual(self.mouse.actions, ["left", "left"])

    def test_missing_release_between_pinches_does_not_count_as_double(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        # never release; just keep pinched long past window
        for _ in range(30):
            self.clock.advance(0.05)
            state = self.update(pinch_hand())
        self.assertEqual(self.mouse.actions, [])
        self.assertTrue(state.pinched)
        # one release+timeout => single left click only
        self.release_and_wait()
        self.assertEqual(self.mouse.actions, ["left"])

    def test_third_pinch_starts_new_sequence(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.update(pointing_hand())
        self.clock.advance(0.1)
        self.update(pinch_hand())
        self.update(pointing_hand())  # right click
        self.assertEqual(self.mouse.actions, ["right"])

        self.clock.advance(0.4)
        self.update(pinch_hand())
        self.update(pointing_hand())
        self.clock.advance(0.41)
        state = self.update(pointing_hand())
        self.assertIs(state.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(self.mouse.actions, ["right", "left"])

    def test_cooldown_blocks_fast_second_left_click(self) -> None:
        engine = GestureEngine(
            self.mouse,
            click_debounce_s=0.60,
            double_pinch_window_s=0.20,
            clicks_enabled=True,
            clock=self.clock,
        )
        engine.update(pointing_hand(), WIDTH, HEIGHT)
        engine.update(pinch_hand(), WIDTH, HEIGHT)
        engine.update(pointing_hand(), WIDTH, HEIGHT)
        self.clock.advance(0.21)
        first = engine.update(pointing_hand(), WIDTH, HEIGHT)
        self.assertIs(first.gesture, Gesture.LEFT_CLICK)

        # Second sequence completes within cooldown window.
        self.clock.advance(0.1)
        engine.update(pinch_hand(), WIDTH, HEIGHT)
        engine.update(pointing_hand(), WIDTH, HEIGHT)
        self.clock.advance(0.21)
        blocked = engine.update(pointing_hand(), WIDTH, HEIGHT)
        self.assertNotEqual(blocked.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(self.mouse.actions, ["left"])

        # After cooldown elapses, next sequence can click.
        self.clock.advance(0.5)
        engine.update(pinch_hand(), WIDTH, HEIGHT)
        engine.update(pointing_hand(), WIDTH, HEIGHT)
        self.clock.advance(0.21)
        allowed = engine.update(pointing_hand(), WIDTH, HEIGHT)
        self.assertIs(allowed.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(self.mouse.actions, ["left", "left"])

    def test_cooldown_blocks_right_click_after_recent_left(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.release_and_wait()  # left at t=0.41
        self.assertEqual(self.mouse.actions, ["left"])

        # second pinch starts soon after; release happens within cooldown window
        self.clock.advance(0.1)
        self.update(pinch_hand())
        self.update(pointing_hand())
        self.clock.advance(0.1)
        self.update(pinch_hand())
        state = self.update(pointing_hand())  # would be right click but cooldown
        self.assertNotEqual(state.gesture, Gesture.RIGHT_CLICK)
        self.assertEqual(self.mouse.actions, ["left"])

    def test_startup_pinch_does_not_click(self) -> None:
        startup = self.update(pinch_hand())
        self.assertTrue(startup.pinched)
        self.assertIs(startup.gesture, Gesture.NONE)
        self.assertEqual(self.mouse.actions, [])

        self.update(pointing_hand())  # release arms
        self.clock.advance(0.5)
        self.update(pointing_hand())
        self.assertEqual(self.mouse.actions, [])

        self.update(pinch_hand())
        self.release_and_wait()
        self.assertEqual(self.mouse.actions, ["left"])

    def test_hand_loss_cancels_pending_left_click(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.update(pointing_hand())  # pending left
        self.assertTrue(self.engine.update(None, WIDTH, HEIGHT).hand_detected is False)
        self.clock.advance(1.0)
        self.update(pointing_hand())
        self.assertEqual(self.mouse.actions, [])

    def test_hand_loss_during_first_pinch_cancels(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.update(None)
        self.clock.advance(1.0)
        self.update(pointing_hand())
        self.assertEqual(self.mouse.actions, [])

    def test_pause_resume_cancels_pending_sequence(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        pending = self.update(pointing_hand())
        self.assertTrue(pending.pending_left_click)

        # pause is represented as no-hand feed
        self.update(None)
        # resume sees open hand
        self.clock.advance(1.0)
        resumed = self.update(pointing_hand())
        self.assertFalse(resumed.pending_left_click)
        self.assertEqual(self.mouse.actions, [])

    def test_reacquire_while_pinched_does_not_click(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.release_and_wait()
        self.assertEqual(self.mouse.actions, ["left"])

        self.update(None)  # hand lost
        reacquired = self.update(pinch_hand())  # reacquired while pinched
        self.assertTrue(reacquired.pinched)
        self.clock.advance(1.0)
        self.update(pinch_hand())
        self.assertEqual(self.mouse.actions, ["left"])

        self.update(pointing_hand())  # arm
        self.clock.advance(0.4)
        self.update(pinch_hand())
        self.release_and_wait()
        self.assertEqual(self.mouse.actions, ["left", "left"])

    def test_hysteresis_keeps_pinch_alive_in_release_band(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        points = _base()
        points[lm.THUMB_TIP] = (270, 210)  # between close and release
        state = self.update(_observation(points))
        self.assertTrue(state.pinched)
        self.assertEqual(self.mouse.actions, [])

    def test_invalid_thresholds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            GestureEngine(self.mouse, pinch_close_ratio=0.5, pinch_release_ratio=0.3)

    def test_clicks_disabled_never_calls_mouse(self) -> None:
        engine = GestureEngine(
            self.mouse,
            click_debounce_s=0.0,
            double_pinch_window_s=0.4,
            clicks_enabled=False,
            clock=self.clock,
        )
        engine.update(pointing_hand(), WIDTH, HEIGHT)
        engine.update(pinch_hand(), WIDTH, HEIGHT)
        engine.update(pointing_hand(), WIDTH, HEIGHT)
        self.clock.advance(0.5)
        state = engine.update(pointing_hand(), WIDTH, HEIGHT)
        self.assertIsNot(state.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(self.mouse.actions, [])

    def test_clicks_can_be_toggled_at_runtime(self) -> None:
        self.engine.clicks_enabled = False
        self.assertFalse(self.engine.clicks_enabled)
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.update(pointing_hand())
        self.clock.advance(0.5)
        self.update(pointing_hand())
        self.assertEqual(self.mouse.actions, [])

        self.engine.clicks_enabled = True
        self.assertTrue(self.engine.clicks_enabled)
        self.update(pointing_hand())
        self.update(pinch_hand())
        self.release_and_wait()
        self.assertEqual(self.mouse.actions, ["left"])

    def test_open_palm_not_move_while_waiting(self) -> None:
        self.update(pointing_hand())
        self.update(pinch_hand())
        state = self.update(open_palm_hand())  # release into waiting
        self.assertTrue(state.pending_left_click)
        # should not report MOVE/PAUSE as active cursor-driving gesture; waiting owns state
        self.assertNotEqual(state.gesture, Gesture.MOVE)


class IntegratedFakeMouse:
    screen_size = (1920, 1080)

    def __init__(self) -> None:
        self.moves: list[tuple[int, int]] = []
        self.left_clicks = 0
        self.right_clicks = 0
        self.click_positions: list[tuple[int, int] | None] = []
        self.right_click_positions: list[tuple[int, int] | None] = []
        self._position: tuple[int, int] | None = None

    @property
    def position(self) -> tuple[int, int] | None:
        return self._position

    @property
    def clicks(self) -> int:
        return self.left_clicks

    def left_click(self) -> None:
        self.left_clicks += 1
        self.click_positions.append(self._position)

    def right_click(self) -> None:
        self.right_clicks += 1
        self.right_click_positions.append(self._position)

    def move_to(self, x: float, y: float) -> tuple[int, int]:
        point = (int(round(x)), int(round(y)))
        self.moves.append(point)
        self._position = point
        return point


class PinchWithCursorTests(unittest.TestCase):
    """Pinch clicking locks the cursor at its pre-pinch position."""

    def test_left_click_after_timeout_uses_locked_position(self) -> None:
        mouse = IntegratedFakeMouse()
        clock = FakeClock()
        cursor = CursorMover(mouse, margin=0.18, clock=clock)
        engine = GestureEngine(mouse, clicks_enabled=True, clock=clock, double_pinch_window_s=0.4)

        pointing = pointing_hand()
        tip = pointing.landmarks[lm.INDEX_TIP]
        cursor.update((float(tip[0]), float(tip[1])))
        engine.update(pointing, WIDTH, HEIGHT)
        lock = mouse.position
        self.assertIsNotNone(lock)

        pinched = pinch_hand()
        pinched.landmarks[lm.THUMB_TIP] = (330 / WIDTH, 210 / HEIGHT, 0.0)
        pinched.landmarks[lm.INDEX_TIP] = (325 / WIDTH, 215 / HEIGHT, 0.0)
        pinch_tip = (float(pinched.landmarks[lm.INDEX_TIP][0]), float(pinched.landmarks[lm.INDEX_TIP][1]))

        state = engine.update(pinched, WIDTH, HEIGHT)
        update = cursor.update(pinch_tip, freeze=state.lock_cursor)
        self.assertEqual(update.screen_xy, lock)
        self.assertFalse(update.moving)
        self.assertEqual(update.status, "PINCH LOCKED")
        self.assertEqual(mouse.left_clicks, 0)

        # release -> waiting, still locked
        clock.advance(0.05)
        state = engine.update(pointing, WIDTH, HEIGHT)
        update = cursor.update((float(tip[0]), float(tip[1])), freeze=state.lock_cursor)
        self.assertTrue(state.pending_left_click)
        self.assertEqual(update.screen_xy, lock)
        self.assertEqual(mouse.left_clicks, 0)

        # timeout fires left click; cursor was still locked on previous frame
        clock.advance(0.4)
        state = engine.update(pointing, WIDTH, HEIGHT)
        self.assertIs(state.gesture, Gesture.LEFT_CLICK)
        self.assertEqual(mouse.left_clicks, 1)
        self.assertEqual(mouse.click_positions, [lock])

        # after click, cursor resumes
        resumed = cursor.update((float(tip[0]), float(tip[1])), freeze=state.lock_cursor)
        self.assertTrue(resumed.moving)

    def test_double_pinch_right_click_uses_locked_position(self) -> None:
        mouse = IntegratedFakeMouse()
        clock = FakeClock()
        cursor = CursorMover(mouse, margin=0.18, clock=clock)
        engine = GestureEngine(mouse, clicks_enabled=True, clock=clock, double_pinch_window_s=0.4)

        pointing = pointing_hand()
        tip = pointing.landmarks[lm.INDEX_TIP]
        cursor.update((float(tip[0]), float(tip[1])))
        engine.update(pointing, WIDTH, HEIGHT)
        lock = mouse.position

        pinched = pinch_hand()
        pinched.landmarks[lm.THUMB_TIP] = (330 / WIDTH, 210 / HEIGHT, 0.0)
        pinched.landmarks[lm.INDEX_TIP] = (325 / WIDTH, 215 / HEIGHT, 0.0)
        pinch_tip = (float(pinched.landmarks[lm.INDEX_TIP][0]), float(pinched.landmarks[lm.INDEX_TIP][1]))

        # first pinch + release
        state = engine.update(pinched, WIDTH, HEIGHT)
        cursor.update(pinch_tip, freeze=state.lock_cursor)
        clock.advance(0.05)
        state = engine.update(pointing, WIDTH, HEIGHT)
        cursor.update((float(tip[0]), float(tip[1])), freeze=state.lock_cursor)
        self.assertTrue(state.pending_left_click)

        # second pinch before timeout
        clock.advance(0.1)
        state = engine.update(pinched, WIDTH, HEIGHT)
        update = cursor.update(pinch_tip, freeze=state.lock_cursor)
        self.assertIs(state.phase, GesturePhase.SECOND_PINCH)
        self.assertEqual(update.screen_xy, lock)
        self.assertEqual(mouse.left_clicks, 0)

        # release second pinch -> right click at locked position
        clock.advance(0.05)
        state = engine.update(pointing, WIDTH, HEIGHT)
        self.assertIs(state.gesture, Gesture.RIGHT_CLICK)
        self.assertEqual(mouse.left_clicks, 0)
        self.assertEqual(mouse.right_clicks, 1)
        self.assertEqual(mouse.right_click_positions, [lock])

        clock.advance(0.5)
        state = engine.update(pointing, WIDTH, HEIGHT)
        self.assertEqual(mouse.left_clicks, 0)
        self.assertEqual(mouse.right_clicks, 1)


if __name__ == "__main__":
    unittest.main()
