from __future__ import annotations
import unittest
from microtorch import ConstantLR, Parameter, SGD


class TestConstantLR(unittest.TestCase):
    def test_constant_factor_and_restore(self):
        p = Parameter([1.0])
        opt = SGD([p], lr=0.1)
        sched = ConstantLR(opt, factor=0.5, total_iters=2)

        self.assertAlmostEqual(opt.lr, 0.05, places=6)
        sched.step()  # epoch 1
        self.assertAlmostEqual(opt.lr, 0.05, places=6)
        sched.step()  # epoch 2 -> restores base_lr
        self.assertAlmostEqual(opt.lr, 0.1, places=6)

    def test_validation_guards(self):
        p = Parameter([1.0])
        opt = SGD([p], lr=0.1)
        with self.assertRaises(ValueError):
            ConstantLR(opt, factor=1.5)
        with self.assertRaises(ValueError):
            ConstantLR(opt, total_iters=-1)


if __name__ == "__main__":
    unittest.main()
