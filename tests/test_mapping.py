import unittest

from air_mouse.mapping import map_normalized_to_screen


class MappingTests(unittest.TestCase):
    def test_maps_center(self) -> None:
        self.assertEqual(map_normalized_to_screen(0.5, 0.5, 101, 101), (50, 50))

    def test_corners_without_margin(self) -> None:
        self.assertEqual(map_normalized_to_screen(0.0, 0.0, 1920, 1080), (0, 0))
        self.assertEqual(map_normalized_to_screen(1.0, 1.0, 1920, 1080), (1919, 1079))

    def test_margin_edges_reach_screen_edges(self) -> None:
        left = map_normalized_to_screen(0.18, 0.5, 1920, 1080, margin=0.18)
        right = map_normalized_to_screen(0.82, 0.5, 1920, 1080, margin=0.18)
        self.assertEqual(left[0], 0)
        self.assertEqual(right[0], 1919)

    def test_out_of_range_is_clamped(self) -> None:
        self.assertEqual(
            map_normalized_to_screen(-1.0, 2.0, 100, 100, margin=0.1), (0, 99)
        )

    def test_invalid_margin_rejected(self) -> None:
        with self.assertRaises(ValueError):
            map_normalized_to_screen(0.5, 0.5, 100, 100, margin=0.5)
        with self.assertRaises(ValueError):
            map_normalized_to_screen(0.5, 0.5, 100, 100, margin=-0.1)

    def test_sensitivity_scales_around_center(self) -> None:
        self.assertEqual(
            map_normalized_to_screen(0.75, 0.25, 101, 101, sensitivity=2.0),
            (100, 0),
        )
        self.assertEqual(
            map_normalized_to_screen(0.75, 0.25, 101, 101, sensitivity=1.0),
            (75, 25),
        )

    def test_sensitivity_never_leaves_screen(self) -> None:
        for nx in (-2.0, 0.0, 0.5, 1.0, 3.0):
            for ny in (-2.0, 0.0, 0.5, 1.0, 3.0):
                x, y = map_normalized_to_screen(
                    nx, ny, 1920, 1080, margin=0.18, sensitivity=3.0
                )
                self.assertGreaterEqual(x, 0)
                self.assertLessEqual(x, 1919)
                self.assertGreaterEqual(y, 0)
                self.assertLessEqual(y, 1079)

    def test_invalid_sensitivity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            map_normalized_to_screen(0.5, 0.5, 100, 100, sensitivity=0.0)
        with self.assertRaises(ValueError):
            map_normalized_to_screen(0.5, 0.5, 100, 100, sensitivity=-1.0)


if __name__ == "__main__":
    unittest.main()
