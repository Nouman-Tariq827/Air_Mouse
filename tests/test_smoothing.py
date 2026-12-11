import unittest

from air_mouse.smoothing import LowPassFilter, OneEuroFilter


class LowPassFilterTests(unittest.TestCase):
    def test_first_value_passes_through(self) -> None:
        filt = LowPassFilter()
        self.assertEqual(filt(42.0, 0.5), 42.0)

    def test_moves_towards_target(self) -> None:
        filt = LowPassFilter()
        filt(0.0, 0.5)
        value = filt(100.0, 0.5)
        self.assertAlmostEqual(value, 50.0)

    def test_reset_forgets_state(self) -> None:
        filt = LowPassFilter()
        filt(10.0, 0.5)
        filt.reset()
        self.assertEqual(filt(7.0, 0.5), 7.0)


class OneEuroFilterTests(unittest.TestCase):
    def test_first_sample_is_returned(self) -> None:
        filt = OneEuroFilter()
        self.assertEqual(filt(12.5, 1 / 60), 12.5)

    def test_converges_to_steady_value(self) -> None:
        filt = OneEuroFilter(min_cutoff=1.0, beta=0.0)
        output = 0.0
        for _ in range(240):
            output = filt(100.0, 1 / 60)
        self.assertAlmostEqual(output, 100.0, places=2)

    def test_reduces_jitter_amplitude(self) -> None:
        filt = OneEuroFilter(min_cutoff=1.0, beta=0.0)
        noisy = [100.0 + (8.0 if i % 2 else -8.0) for i in range(120)]
        outputs = [filt(value, 1 / 60) for value in noisy]
        tail = outputs[-40:]
        span = max(tail) - min(tail)
        self.assertLess(span, 2.0)

    def test_reset_starts_fresh(self) -> None:
        filt = OneEuroFilter()
        filt(50.0, 1 / 60)
        filt.reset()
        self.assertEqual(filt(3.0, 1 / 60), 3.0)

    def test_seed_sets_starting_point(self) -> None:
        filt = OneEuroFilter()
        filt.seed(10.0)
        value = filt(20.0, 1 / 60)
        self.assertGreaterEqual(value, 10.0)
        self.assertLess(value, 20.0)

    def test_non_positive_dt_is_handled(self) -> None:
        filt = OneEuroFilter()
        filt(1.0, 1 / 60)
        self.assertTrue(0.0 <= filt(2.0, 0.0) <= 2.0)

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            OneEuroFilter(min_cutoff=0.0)
        with self.assertRaises(ValueError):
            OneEuroFilter(beta=-1.0)
        with self.assertRaises(ValueError):
            OneEuroFilter(derivative_cutoff=0.0)


if __name__ == "__main__":
    unittest.main()
