import unittest
from unittest.mock import patch

from air_mouse.mouse_controller import MouseController


class MouseControllerTests(unittest.TestCase):
    def test_moves_are_clamped_inside_screen(self) -> None:
        with patch("air_mouse.mouse_controller.pyautogui") as fake:
            fake.size.return_value = (1920, 1080)
            controller = MouseController(min_move_px=0.0)
            controller.move_to(-50.0, 5000.0)
            fake.moveTo.assert_called_once_with(
                1, 1078, duration=0.0, _pause=False
            )

    def test_rounds_to_nearest_pixel(self) -> None:
        with patch("air_mouse.mouse_controller.pyautogui") as fake:
            fake.size.return_value = (1920, 1080)
            controller = MouseController(min_move_px=0.0)
            result = controller.move_to(100.4, 200.6)
            self.assertEqual(result, (100, 201))
            fake.moveTo.assert_called_once_with(
                100, 201, duration=0.0, _pause=False
            )

    def test_small_moves_are_coalesced(self) -> None:
        with patch("air_mouse.mouse_controller.pyautogui") as fake:
            fake.size.return_value = (1920, 1080)
            controller = MouseController(min_move_px=2.0)
            controller.move_to(100, 200)
            result = controller.move_to(100, 201)
            self.assertEqual(result, (100, 200))
            fake.moveTo.assert_called_once()

    def test_position_reads_live_cursor_and_falls_back(self) -> None:
        with patch("air_mouse.mouse_controller.pyautogui") as fake:
            fake.size.return_value = (1920, 1080)
            fake.position.return_value = (321, 123)
            controller = MouseController(min_move_px=0.0)
            self.assertEqual(controller.position, (321, 123))

            controller.move_to(100, 200)
            fake.position.side_effect = RuntimeError("cursor unavailable")
            self.assertEqual(controller.position, (100, 200))

    def test_left_click_uses_left_button(self) -> None:
        with patch("air_mouse.mouse_controller.pyautogui") as fake:
            fake.size.return_value = (1920, 1080)
            controller = MouseController()
            controller.left_click()
            fake.click.assert_called_once_with(button="left", _pause=False)

    def test_cursor_pipeline_never_clicks(self) -> None:
        with patch("air_mouse.mouse_controller.pyautogui") as fake:
            fake.size.return_value = (1920, 1080)
            controller = MouseController(min_move_px=0.0)
            controller.move_to(400, 300)
            fake.click.assert_not_called()
            fake.mouseDown.assert_not_called()
            fake.mouseUp.assert_not_called()
            fake.scroll.assert_not_called()


if __name__ == "__main__":
    unittest.main()
