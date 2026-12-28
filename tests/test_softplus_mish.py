from __future__ import annotations
import math
import unittest
from microtorch import Mish, Softplus, Tensor


class TestSoftplusAndMish(unittest.TestCase):
    def test_softplus_forward_and_backward(self):
        x = Tensor([0.0, 25.0], requires_grad=True)
        act = Softplus(beta=1.0, threshold=20.0)
        y = act(x)
        self.assertAlmostEqual(y._flat[0], math.log(2.0), places=6)
        self.assertAlmostEqual(y._flat[1], 25.0, places=6)

        y.sum().backward()
        self.assertAlmostEqual(x.grad._flat[0], 0.5, places=6)
        self.assertAlmostEqual(x.grad._flat[1], 1.0, places=6)

        with self.assertRaises(ValueError):
            Softplus(beta=0.0)

    def test_mish_forward_and_backward(self):
        x = Tensor([0.0, 1.0], requires_grad=True)
        act = Mish()
        y = act(x)
        expected_1 = 1.0 * math.tanh(math.log1p(math.exp(1.0)))
        self.assertAlmostEqual(y._flat[0], 0.0, places=6)
        self.assertAlmostEqual(y._flat[1], expected_1, places=6)

        y.sum().backward()
        self.assertAlmostEqual(x.grad._flat[0], math.tanh(math.log(2.0)), places=6)
        self.assertGreater(x.grad._flat[1], 1.0)


if __name__ == "__main__":
    unittest.main()
