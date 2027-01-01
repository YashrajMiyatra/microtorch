import math
import unittest

from microtorch import NLLLoss, Tensor


class TestNLLLoss(unittest.TestCase):
    def test_forward_and_finite_difference_backward(self):
        lp_data = [
            [math.log(0.7), math.log(0.2), math.log(0.1)],
            [math.log(0.1), math.log(0.3), math.log(0.6)],
        ]
        tgt = Tensor([0, 2])
        lp = Tensor(lp_data, requires_grad=True)

        loss = NLLLoss(reduction="mean")(lp, tgt)
        expected = -(math.log(0.7) + math.log(0.6)) / 2.0
        self.assertAlmostEqual(loss.item(), expected, places=6)

        loss.backward()
        eps = 1e-6
        flat0 = list(lp._flat)
        for idx in range(len(flat0)):
            p_plus = list(flat0)
            p_minus = list(flat0)
            p_plus[idx] += eps
            p_minus[idx] -= eps
            f_plus = NLLLoss(reduction="mean")(Tensor([p_plus[:3], p_plus[3:]]), tgt).item()
            f_minus = NLLLoss(reduction="mean")(Tensor([p_minus[:3], p_minus[3:]]), tgt).item()
            self.assertAlmostEqual(lp.grad._flat[idx], (f_plus - f_minus) / (2.0 * eps), places=5)

    def test_1d_and_sum_reduction(self):
        lp = Tensor([math.log(0.25), math.log(0.75)], requires_grad=True)
        loss = NLLLoss(reduction="sum")(lp, Tensor([1]))
        self.assertAlmostEqual(loss.item(), -math.log(0.75), places=6)
        loss.backward()
        self.assertEqual(lp.grad.data, [0.0, -1.0])

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            NLLLoss(reduction="none")
        with self.assertRaises(ValueError):
            NLLLoss()(Tensor([[0.0, 0.0]]), Tensor([2]))
        with self.assertRaises(ValueError):
            NLLLoss()(Tensor([[0.0, 0.0]]), Tensor([0, 1]))


if __name__ == "__main__":
    unittest.main()
