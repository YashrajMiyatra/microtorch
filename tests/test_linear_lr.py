from __future__ import annotations
import unittest
from microtorch import LinearLR, Parameter, SGD


class TestLinearLR(unittest.TestCase):
    def test_linear_lr_warmup_and_clamp(self):
        p = Parameter([1.0])
        opt = SGD([p], lr=0.1)
        sched = LinearLR(opt, start_factor=0.2, end_factor=1.0, total_iters=4)

        self.assertAlmostEqual(opt.lr, 0.02, places=6)
        sched.step()
        self.assertAlmostEqual(opt.lr, 0.04, places=6)
        sched.step()
        self.assertAlmostEqual(opt.lr, 0.06, places=6)
        sched.step()
        self.assertAlmostEqual(opt.lr, 0.08, places=6)
        sched.step()
        self.assertAlmostEqual(opt.lr, 0.10, places=6)
        sched.step()
        self.assertAlmostEqual(opt.lr, 0.10, places=6)

    def test_validation_guards(self):
        p = Parameter([1.0])
        opt = SGD([p], lr=0.1)
        with self.assertRaises(ValueError):
            LinearLR(opt, start_factor=0.0)
        with self.assertRaises(ValueError):
            LinearLR(opt, total_iters=0)


if __name__ == "__main__":
    unittest.main()
