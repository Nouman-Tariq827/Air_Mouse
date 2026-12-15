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

    def test_negative_double_pinch_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Settings(double_pinch_window_ms=-1).validate()

    def test_negative_min_pinch_duration_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Settings(min_pinch_duration_ms=-1).validate()

    def test_clicks_enabled_by_default(self) -> None:
        settings = Settings()
        self.assertTrue(settings.clicks_enabled)
        settings.validate()

    def test_pinch_lock_enabled_by_default(self) -> None:
        settings = Settings()
        self.assertTrue(settings.pinch_lock_cursor)
        self.assertFalse(Settings(pinch_lock_cursor=False).pinch_lock_cursor)

    def test_cursor_sensitivity_bounds(self) -> None:
        Settings(cursor_sensitivity=0.5).validate()
        Settings(cursor_sensitivity=3.0).validate()
        with self.assertRaises(ValueError):
            Settings(cursor_sensitivity=0.4).validate()
        with self.assertRaises(ValueError):
            Settings(cursor_sensitivity=3.1).validate()


if __name__ == "__main__":
    unittest.main()
