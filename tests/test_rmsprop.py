from __future__ import annotations
import unittest
from microtorch import Parameter, RMSprop


class TestRMSprop(unittest.TestCase):
    def test_rmsprop_convergence(self):
        # Minimize f(x) = (x - 3)^2
        p = Parameter([0.0])
        opt = RMSprop([p], lr=0.1, alpha=0.9)

        for _ in range(100):
            opt.zero_grad()
            loss = (p - 3.0) ** 2.0
            loss.backward()
            opt.step()

        self.assertAlmostEqual(p.item(), 3.0, places=2)

    def test_rmsprop_centered_and_momentum(self):
        p = Parameter([5.0, -5.0])
        opt = RMSprop([p], lr=0.05, alpha=0.95, momentum=0.9, centered=True)

        for _ in range(150):
            opt.zero_grad()
            loss = (p * p).sum()
            loss.backward()
            opt.step()

        self.assertAlmostEqual(p._flat[0], 0.0, places=2)
        self.assertAlmostEqual(p._flat[1], 0.0, places=2)

    def test_rmsprop_weight_decay(self):
        p = Parameter([2.0])
        opt = RMSprop([p], lr=0.1, weight_decay=0.5)
        opt.zero_grad()
        loss = (p - 2.0) ** 2.0  # gradient wrt p is 0, only weight decay applies
        loss.backward()
        opt.step()
        self.assertLess(p.item(), 2.0)

    def test_validation_errors(self):
        p = Parameter([1.0])
        with self.assertRaises(ValueError):
            RMSprop([p], lr=-0.1)
        with self.assertRaises(ValueError):
            RMSprop([p], alpha=1.0)
        with self.assertRaises(ValueError):
            RMSprop([p], momentum=-0.5)


if __name__ == "__main__":
    unittest.main()
