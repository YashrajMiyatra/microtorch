from __future__ import annotations
import math
import unittest
from microtorch import ELU, LeakyReLU, Tensor


class TestLeakyReLUAndELU(unittest.TestCase):
    def test_leaky_relu_forward_and_backward(self):
        x = Tensor([-2.0, 3.0], requires_grad=True)
        act = LeakyReLU(negative_slope=0.1)
        y = act(x)
        self.assertAlmostEqual(y._flat[0], -0.2, places=6)
        self.assertAlmostEqual(y._flat[1], 3.0, places=6)

        y.sum().backward()
        self.assertAlmostEqual(x.grad._flat[0], 0.1, places=6)
        self.assertAlmostEqual(x.grad._flat[1], 1.0, places=6)

    def test_elu_forward_and_backward(self):
        x = Tensor([-1.0, 2.0], requires_grad=True)
        act = ELU(alpha=1.5)
        y = act(x)
        self.assertAlmostEqual(y._flat[0], 1.5 * (math.exp(-1.0) - 1.0), places=6)
        self.assertAlmostEqual(y._flat[1], 2.0, places=6)

        y.sum().backward()
        self.assertAlmostEqual(x.grad._flat[0], 1.5 * math.exp(-1.0), places=6)
        self.assertAlmostEqual(x.grad._flat[1], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
