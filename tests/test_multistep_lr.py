from __future__ import annotations
import unittest
from microtorch import MultiStepLR, Parameter, SGD


class TestMultiStepLR(unittest.TestCase):
    def test_multistep_decay_schedule(self):
        p = Parameter([1.0])
        opt = SGD([p], lr=0.1)
        sched = MultiStepLR(opt, milestones=[2, 4], gamma=0.5)

        self.assertAlmostEqual(opt.lr, 0.1, places=6)
        sched.step()  # epoch 1
        self.assertAlmostEqual(opt.lr, 0.1, places=6)
        sched.step()  # epoch 2 -> milestone
        self.assertAlmostEqual(opt.lr, 0.05, places=6)
        sched.step()  # epoch 3
        self.assertAlmostEqual(opt.lr, 0.05, places=6)
        sched.step()  # epoch 4 -> milestone
        self.assertAlmostEqual(opt.lr, 0.025, places=6)

    def test_validation_guards(self):
        p = Parameter([1.0])
        opt = SGD([p], lr=0.1)
        with self.assertRaises(ValueError):
            MultiStepLR(opt, milestones=[-1, 3])
        with self.assertRaises(ValueError):
            MultiStepLR(opt, milestones=[2], gamma=-0.1)


if __name__ == "__main__":
    unittest.main()
