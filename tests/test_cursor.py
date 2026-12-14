import unittest

from air_mouse.cursor import CursorMover
from air_mouse.mapping import map_normalized_to_screen


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeMouse:
    def __init__(self, screen_size: tuple[int, int] = (100, 100)) -> None:
        self._screen_size = screen_size
        self.moves: list[tuple[int, int]] = []
        self.clicks = 0
        self._position: tuple[int, int] | None = None

    @property
    def screen_size(self) -> tuple[int, int]:
        return self._screen_size

    @property
    def position(self) -> tuple[int, int] | None:
        return self._position

    def move_to(self, x: float, y: float) -> tuple[int, int]:
        point = (int(round(x)), int(round(y)))
        self.moves.append(point)
        self._position = point
        return point


class CursorMoverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mouse = FakeMouse()
        self.clock = FakeClock()
        self.mover = CursorMover(self.mouse, margin=0.18, clock=self.clock)

    def step(
        self,
        tip,
        *,
        paused: bool = False,
        freeze: bool = False,
        dt: float = 1.0 / 60.0,
    ):
        self.clock.advance(dt)
        return self.mover.update(tip, paused=paused, freeze=freeze)

    def test_missing_hand_stops_movement(self) -> None:
        update = self.mover.update(None)
        self.assertFalse(update.moving)
        self.assertIsNone(update.screen_xy)
        self.assertEqual(update.status, "NO HAND")
        self.assertEqual(self.mouse.moves, [])

    def test_pause_stops_movement_until_resumed(self) -> None:
        paused = self.step((0.5, 0.5), paused=True)
        self.assertFalse(paused.moving)
        self.assertEqual(paused.status, "PAUSED")
        self.assertEqual(self.mouse.moves, [])

        resumed = self.step((0.5, 0.5))
        self.assertTrue(resumed.moving)
        self.assertEqual(resumed.status, "ACTIVE")
        self.assertEqual(resumed.screen_xy, (50, 50))

    def test_index_tip_moves_cursor(self) -> None:
        update = self.step((0.5, 0.5))
        self.assertTrue(update.moving)
        self.assertEqual(update.screen_xy, (50, 50))
        self.assertEqual(self.mouse.moves, [(50, 50)])
        self.assertEqual(self.mouse.clicks, 0)

    def test_positions_never_exceed_screen_bounds(self) -> None:
        for tip in ((-5.0, 5.0), (0.0, 0.0), (1.0, 1.0), (5.0, -5.0)):
            update = self.step(tip)
            assert update.screen_xy is not None
            x, y = update.screen_xy
            self.assertGreaterEqual(x, 0)
            self.assertLessEqual(x, 99)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(y, 99)

    def test_missing_hand_resets_smoothing(self) -> None:
        for _ in range(30):
            self.step((0.2, 0.2))
        self.mover.update(None)
        update = self.step((0.8, 0.8))
        expected = map_normalized_to_screen(
            0.8, 0.8, *self.mouse.screen_size, margin=0.18
        )
        self.assertEqual(update.screen_xy, expected)

    def test_reset_smoothing_jumps_to_raw_position(self) -> None:
        for _ in range(30):
            self.step((0.2, 0.2))
        self.mover.reset_smoothing()
        update = self.step((0.8, 0.8))
        expected = map_normalized_to_screen(
            0.8, 0.8, *self.mouse.screen_size, margin=0.18
        )
        self.assertEqual(update.screen_xy, expected)

    def test_deadzone_suppresses_micro_jitter(self) -> None:
        mover = CursorMover(self.mouse, margin=0.18, deadzone_px=2.5, clock=self.clock)
        start = mover.update((0.5, 0.5), timestamp=self.clock.now)
        self.assertEqual(start.screen_xy, (50, 50))

        for _ in range(12):
            self.clock.advance(1.0 / 60.0)
            update = mover.update((0.503, 0.5), timestamp=self.clock.now)
            self.assertEqual(update.screen_xy, (50, 50))

        self.clock.advance(1.0 / 60.0)
        moved = mover.update((0.54, 0.5), timestamp=self.clock.now)
        assert moved.screen_xy is not None
        self.assertGreater(moved.screen_xy[0], 50)

    def test_resume_eases_without_jump(self) -> None:
        self.step((0.5, 0.5))
        self.step((0.5, 0.5), freeze=True)
        first = self.step((0.8, 0.8))
        assert first.screen_xy is not None
        self.assertLessEqual(first.screen_xy[0] - 50, 15)
        self.assertLessEqual(first.screen_xy[1] - 50, 15)

    def test_freeze_locks_at_actual_cursor_position(self) -> None:
        normal = self.step((0.5, 0.5))
        self.assertEqual(normal.screen_xy, (50, 50))
        move_count = len(self.mouse.moves)

        locked = self.step((0.8, 0.8), freeze=True)
        self.assertFalse(locked.moving)
        self.assertEqual(locked.screen_xy, (50, 50))
        self.assertEqual(locked.status, "PINCH LOCKED")
        self.assertEqual(len(self.mouse.moves), move_count)

    def test_small_landmark_changes_do_not_move_locked_cursor(self) -> None:
        self.step((0.5, 0.5))
        self.step((0.5, 0.5), freeze=True)
        move_count = len(self.mouse.moves)
        for tip in ((0.51, 0.49), (0.49, 0.52), (0.53, 0.47), (0.5, 0.5)):
            update = self.step(tip, freeze=True)
            self.assertEqual(update.screen_xy, (50, 50))
            self.assertEqual(update.status, "PINCH LOCKED")
        self.assertEqual(len(self.mouse.moves), move_count)

    def test_freeze_without_known_position_does_not_move(self) -> None:
        update = self.step((0.5, 0.5), freeze=True)
        self.assertIsNone(update.screen_xy)
        self.assertFalse(update.moving)
        self.assertEqual(update.status, "PINCH LOCKED")
        self.assertEqual(self.mouse.moves, [])

    def test_release_resumes_without_jump(self) -> None:
        self.step((0.5, 0.5))
        self.step((0.5, 0.5), freeze=True)

        target = map_normalized_to_screen(
            0.7, 0.7, *self.mouse.screen_size, margin=0.18
        )
        first = self.step((0.7, 0.7))
        assert first.screen_xy is not None
        distance = (
            (first.screen_xy[0] - 50) ** 2 + (first.screen_xy[1] - 50) ** 2
        ) ** 0.5
        self.assertGreater(distance, 0.0)
        self.assertLessEqual(distance, 10.0)
        self.assertEqual(first.status, "ACTIVE")

        for _ in range(40):
            update = self.step((0.7, 0.7))
        self.assertEqual(update.screen_xy, target)

    def test_hand_loss_resets_lock(self) -> None:
        self.step((0.5, 0.5))
        self.step((0.5, 0.5), freeze=True)
        lost = self.step(None)
        self.assertEqual(lost.status, "NO HAND")
        self.assertIsNone(self.mover.locked_position)

        expected = map_normalized_to_screen(
            0.3, 0.3, *self.mouse.screen_size, margin=0.18
        )
        resumed = self.step((0.3, 0.3))
        self.assertEqual(resumed.screen_xy, expected)

    def test_pause_clears_lock_without_movement_or_jump(self) -> None:
        self.step((0.5, 0.5))
        self.step((0.5, 0.5), freeze=True)
        move_count = len(self.mouse.moves)

        paused = self.step((0.8, 0.8), paused=True)
        self.assertEqual(paused.status, "PAUSED")
        self.assertEqual(len(self.mouse.moves), move_count)
        self.assertIsNone(self.mover.locked_position)

        resumed = self.step((0.5, 0.5))
        self.assertEqual(resumed.status, "ACTIVE")
        self.assertEqual(resumed.screen_xy, (50, 50))

    def test_invalid_parameters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CursorMover(self.mouse, margin=0.5)
        with self.assertRaises(ValueError):
            CursorMover(self.mouse, sensitivity=0.0)


if __name__ == "__main__":
    unittest.main()
