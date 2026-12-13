from __future__ import annotations
import math
import unittest
from microtorch import Tensor, RMSNorm


class TestRMSNorm(unittest.TestCase):
    def test_rmsnorm_forward_values(self):
        norm = RMSNorm(normalized_shape=2, eps=0.0)
        x = Tensor([[3.0, 4.0]], requires_grad=True)
        # rms = sqrt((9 + 16) / 2) = sqrt(12.5)
        y = norm(x)
        rms = math.sqrt(12.5)
        self.assertAlmostEqual(y._flat[0], 3.0 / rms, places=5)
        self.assertAlmostEqual(y._flat[1], 4.0 / rms, places=5)

    def test_rmsnorm_backward_numerical_check(self):
        norm = RMSNorm(normalized_shape=3, eps=1e-6)
        norm.gamma._flat = [1.2, 0.8, 1.5]
        x_data = [[1.0, -2.0, 3.0], [0.5, 1.5, -0.5]]
        x = Tensor(x_data, requires_grad=True)

        weights = [0.7, -1.1, 0.4, 1.3, -0.6, 0.9]
        w_t = Tensor([weights[:3], weights[3:]], requires_grad=False)
        loss = (norm(x) * w_t).sum()
        loss.backward()

        # Finite-difference check on x gradients
        h = 1e-5
        for idx in range(len(x._flat)):
            flat_plus = list(x._flat)
            flat_plus[idx] += h
            x_plus = Tensor([flat_plus[:3], flat_plus[3:]], requires_grad=False)

            flat_minus = list(x._flat)
            flat_minus[idx] -= h
            x_minus = Tensor([flat_minus[:3], flat_minus[3:]], requires_grad=False)

            num_grad = ((norm(x_plus) * w_t).sum().item() - (norm(x_minus) * w_t).sum().item()) / (2 * h)
            self.assertAlmostEqual(x.grad._flat[idx], num_grad, places=4)

        self.assertIsNotNone(norm.gamma.grad)

    def test_rmsnorm_validation(self):
        with self.assertRaises(ValueError):
            RMSNorm(0)
        norm = RMSNorm(4)
        with self.assertRaises(ValueError):
            norm(Tensor([1.0, 2.0, 3.0, 4.0]))  # 1D instead of 2D
        with self.assertRaises(ValueError):
            norm(Tensor([[1.0, 2.0]]))  # wrong feature dimension


if __name__ == "__main__":
    unittest.main()
