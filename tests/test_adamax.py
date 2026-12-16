from __future__ import annotations
import unittest
from microtorch import Parameter, Adamax


class TestAdamax(unittest.TestCase):
    def test_adamax_convergence(self):
        p = Parameter([0.0])
        opt = Adamax([p], lr=0.15, betas=(0.9, 0.99))

        for _ in range(250):
            opt.zero_grad()
            loss = (p - 5.0) ** 2.0
            loss.backward()
            opt.step()

        self.assertAlmostEqual(p.item(), 5.0, places=2)

    def test_adamax_weight_decay_and_validation(self):
        p = Parameter([2.0])
        opt = Adamax([p], lr=0.1, weight_decay=0.5)
        opt.zero_grad()
        loss = (p - 2.0) ** 2.0
        loss.backward()
        opt.step()
        self.assertLess(p.item(), 2.0)

        with self.assertRaises(ValueError):
            Adamax([p], lr=-0.1)
        with self.assertRaises(ValueError):
            Adamax([p], betas=(0.9, 1.2))


if __name__ == "__main__":
    unittest.main()
