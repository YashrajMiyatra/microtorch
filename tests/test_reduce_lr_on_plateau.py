import unittest
from microtorch import Tensor, Linear, SGD, ReduceLROnPlateau


class TestReduceLROnPlateau(unittest.TestCase):
    def test_reduces_lr_in_min_mode_after_patience(self):
        layer = Linear(2, 1)
        opt = SGD(layer.parameters(), lr=0.1)
        sched = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2, threshold=1e-4, min_lr=1e-3)

        self.assertAlmostEqual(sched.step(1.0), 0.1)  # best = 1.0, bad=0
        self.assertAlmostEqual(sched.step(1.0), 0.1)  # bad=1
        self.assertAlmostEqual(sched.step(1.0), 0.1)  # bad=2
        self.assertAlmostEqual(sched.step(1.0), 0.05)  # bad=3 > patience=2 -> reduced

        # Improvement resets bad epochs
        self.assertAlmostEqual(sched.step(0.5), 0.05)
        self.assertEqual(sched.num_bad_epochs, 0)

    def test_max_mode_cooldown_and_min_lr(self):
        layer = Linear(1, 1)
        opt = SGD(layer.parameters(), lr=0.02)
        sched = ReduceLROnPlateau(
            opt, mode="max", factor=0.1, patience=1, threshold=0.05, threshold_mode="abs", cooldown=1, min_lr=0.01
        )
        sched.step(0.5)  # best = 0.5
        sched.step(0.5)  # bad = 1
        self.assertAlmostEqual(sched.step(0.5), 0.01)  # bad = 2 -> reduced & clamped to min_lr
        self.assertEqual(sched.cooldown_counter, 1)

        # Even if bad, cooldown suppresses patience increment
        sched.step(0.4)
        self.assertEqual(sched.cooldown_counter, 0)
        self.assertEqual(sched.num_bad_epochs, 0)

    def test_validation_guards(self):
        opt = SGD([Tensor([1.0])], lr=0.1)
        with self.assertRaises(ValueError):
            ReduceLROnPlateau(opt, mode="invalid")
        with self.assertRaises(ValueError):
            ReduceLROnPlateau(opt, factor=1.0)
        with self.assertRaises(ValueError):
            ReduceLROnPlateau(opt, patience=-1)
        with self.assertRaises(ValueError):
            ReduceLROnPlateau(opt, threshold_mode="foo")


if __name__ == "__main__":
    unittest.main()
