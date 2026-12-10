import unittest

import numpy as np

from air_mouse import landmarks as lm

WIDTH, HEIGHT = 640, 480


def _hand(points: dict[int, tuple[float, float]]) -> np.ndarray:
    normalised = np.zeros((21, 3), dtype=np.float32)
    for index, (x, y) in points.items():
        normalised[index] = (x / WIDTH, y / HEIGHT, 0.0)
    return normalised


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


class LandmarkGeometryTests(unittest.TestCase):
    def test_to_pixel_scales_coordinates(self) -> None:
        hand = _hand(_base())
        pixels = lm.to_pixel(hand, WIDTH, HEIGHT)
        self.assertAlmostEqual(pixels[lm.INDEX_TIP][0], 300.0, delta=1e-3)
        self.assertAlmostEqual(pixels[lm.INDEX_TIP][1], 200.0, delta=1e-3)

    def test_pointing_pose(self) -> None:
        pixels = lm.to_pixel(_hand(_base()), WIDTH, HEIGHT)
        self.assertTrue(lm.is_pointing(pixels))
        self.assertFalse(lm.is_open_palm(pixels))

    def test_open_palm_pose(self) -> None:
        points = _base()
        points.update(
            {
                lm.INDEX_TIP: (300, 190),
                lm.MIDDLE_TIP: (330, 190),
                lm.RING_TIP: (365, 185),
                lm.PINKY_TIP: (390, 200),
            }
        )
        pixels = lm.to_pixel(_hand(points), WIDTH, HEIGHT)
        self.assertTrue(lm.is_open_palm(pixels))
        self.assertFalse(lm.is_pointing(pixels))

    def test_pinch_ratio_detects_touching_fingers(self) -> None:
        points = _base()
        points[lm.THUMB_TIP] = (295, 205)
        pixels = lm.to_pixel(_hand(points), WIDTH, HEIGHT)
        self.assertLess(lm.pinch_ratio(pixels), 0.28)

    def test_pinch_ratio_open_hand_is_large(self) -> None:
        pixels = lm.to_pixel(_hand(_base()), WIDTH, HEIGHT)
        self.assertGreater(lm.pinch_ratio(pixels), 0.45)


if __name__ == "__main__":
    unittest.main()
