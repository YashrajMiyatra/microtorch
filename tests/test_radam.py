from __future__ import annotations
import unittest
from microtorch import Parameter, RAdam


class TestRAdam(unittest.TestCase):
    def test_radam_warmup_and_rectified_convergence(self):
        # First steps use rho_t <= 5 unrectified momentum, then switch to rectified adaptive step
        p = Parameter([0.0])
        opt = RAdam([p], lr=0.1, betas=(0.9, 0.999))

        for _ in range(300):
            opt.zero_grad()
            loss = (p - 4.0) ** 2.0
            loss.backward()
            opt.step()

        self.assertAlmostEqual(p.item(), 4.0, places=2)

    def test_radam_weight_decay_and_validation(self):
        p = Parameter([2.0])
        opt = RAdam([p], lr=0.05, weight_decay=0.5)
        opt.zero_grad()
        loss = (p - 2.0) ** 2.0
        loss.backward()
        opt.step()
        self.assertLess(p.item(), 2.0)

        with self.assertRaises(ValueError):
            RAdam([p], lr=-0.01)
        with self.assertRaises(ValueError):
            RAdam([p], betas=(1.0, 0.999))
        with self.assertRaises(ValueError):
            RAdam([p], eps=-1e-8)


if __name__ == "__main__":
    unittest.main()
