from __future__ import annotations
import unittest
from microtorch import Parameter, SGD, OneCycleLR


class TestOneCycleLR(unittest.TestCase):
    def test_one_cycle_progression(self):
        p = Parameter([1.0, 2.0])
        opt = SGD([p], lr=0.1)
        # max_lr=0.1, total_steps=10, pct_start=0.3, div_factor=10, final_div_factor=100
        # initial_lr = 0.01, min_lr = 0.0001
        # step_size_up = 3, step_size_down = 7
        scheduler = OneCycleLR(
            opt,
            max_lr=0.1,
            total_steps=10,
            pct_start=0.3,
            div_factor=10.0,
            final_div_factor=100.0,
        )

        # Initial step
        self.assertAlmostEqual(opt.lr, 0.01, places=5)

        # Step through warmup
        scheduler.step()
        self.assertGreater(opt.lr, 0.01)
        self.assertLess(opt.lr, 0.1)

        scheduler.step()
        self.assertGreater(opt.lr, 0.05)

        # Peak at step_size_up (step 3)
        scheduler.step()
        self.assertAlmostEqual(opt.lr, 0.1, places=5)

        # Cooldown phase
        scheduler.step()
        self.assertLess(opt.lr, 0.1)

        # Finish steps
        for _ in range(6):
            scheduler.step()

        # At or beyond total_steps
        self.assertAlmostEqual(opt.lr, 0.0001, places=5)

    def test_validation_errors(self):
        p = Parameter([1.0])
        opt = SGD([p], lr=0.01)

        with self.assertRaises(ValueError):
            OneCycleLR(opt, max_lr=0.1, total_steps=0)

        with self.assertRaises(ValueError):
            OneCycleLR(opt, max_lr=0.1, total_steps=10, pct_start=1.5)

        with self.assertRaises(ValueError):
            OneCycleLR(opt, max_lr=0.1, total_steps=10, div_factor=-1.0)


if __name__ == "__main__":
    unittest.main()
