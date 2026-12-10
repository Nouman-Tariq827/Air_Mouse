import unittest

from air_mouse.config import Settings


class SettingsTests(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        Settings().validate()

    def test_pinch_threshold_order_enforced(self) -> None:
        with self.assertRaises(ValueError):
            Settings(pinch_close_ratio=0.5, pinch_release_ratio=0.4).validate()

    def test_margin_bounds(self) -> None:
        with self.assertRaises(ValueError):
            Settings(active_area_margin=0.6).validate()

    def test_negative_debounce_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Settings(click_debounce_ms=-1).validate()

    def test_cursor_sensitivity_bounds(self) -> None:
        Settings(cursor_sensitivity=0.5).validate()
        Settings(cursor_sensitivity=3.0).validate()
        with self.assertRaises(ValueError):
            Settings(cursor_sensitivity=0.4).validate()
        with self.assertRaises(ValueError):
            Settings(cursor_sensitivity=3.1).validate()


if __name__ == "__main__":
    unittest.main()
