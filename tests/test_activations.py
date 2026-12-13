from __future__ import annotations
import unittest
from microtorch import Tensor, SiLU, GELU


class TestActivations(unittest.TestCase):
    def _check_numerical_grad(self, module, x_vals):
        x = Tensor(x_vals, requires_grad=True)
        w = Tensor([[0.4, -0.8, 1.3], [-0.5, 0.9, 0.2]], requires_grad=False)
        loss = (module(x) * w).sum()
        loss.backward()

        h = 1e-5
        for idx in range(len(x._flat)):
            plus = list(x._flat)
            plus[idx] += h
            minus = list(x._flat)
            minus[idx] -= h
            t_plus = Tensor([plus[:3], plus[3:]])
            t_minus = Tensor([minus[:3], minus[3:]])
            num_grad = ((module(t_plus) * w).sum().item() - (module(t_minus) * w).sum().item()) / (2 * h)
            self.assertAlmostEqual(x.grad._flat[idx], num_grad, places=4)

    def test_silu_forward_and_backward(self):
        silu = SiLU()
        y0 = silu(Tensor([[0.0]]))
        self.assertAlmostEqual(y0._flat[0], 0.0, places=6)
        self._check_numerical_grad(silu, [[-1.5, 0.0, 2.0], [0.7, -0.3, 1.2]])

    def test_gelu_forward_and_backward(self):
        gelu = GELU()
        y0 = gelu(Tensor([[0.0]]))
        self.assertAlmostEqual(y0._flat[0], 0.0, places=6)
        self._check_numerical_grad(gelu, [[-1.2, 0.0, 1.8], [0.5, -0.8, 2.1]])


if __name__ == "__main__":
    unittest.main()
