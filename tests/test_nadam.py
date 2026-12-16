from __future__ import annotations
import unittest
from microtorch import Parameter, NAdam


class TestNAdam(unittest.TestCase):
    def test_nadam_convergence(self):
        p = Parameter([0.0])
        opt = NAdam([p], lr=0.1)

        for _ in range(120):
            opt.zero_grad()
            loss = (p - 4.0) ** 2.0
            loss.backward()
            opt.step()

        self.assertAlmostEqual(p.item(), 4.0, places=2)

    def test_nadam_weight_decay_and_validation(self):
        p = Parameter([3.0])
        opt = NAdam([p], lr=0.1, weight_decay=0.5)
        opt.zero_grad()
        loss = (p - 3.0) ** 2.0
        loss.backward()
        opt.step()
        self.assertLess(p.item(), 3.0)

        with self.assertRaises(ValueError):
            NAdam([p], lr=-0.01)
        with self.assertRaises(ValueError):
            NAdam([p], betas=(1.0, 0.999))


if __name__ == "__main__":
    unittest.main()
