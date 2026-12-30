import unittest

from microtorch import HuberLoss, Tensor


class TestHuberLoss(unittest.TestCase):
    def test_quadratic_and_linear_regions(self):
        # diffs: [0.5, -2.0] with delta=1.0
        # 0.5 -> 0.5 * 0.5^2 = 0.125
        # -2.0 -> 1.0 * (2.0 - 0.5) = 1.5
        # mean -> (0.125 + 1.5) / 2 = 0.8125
        pred = Tensor([1.5, 0.0], requires_grad=True)
        target = Tensor([1.0, 2.0])
        criterion = HuberLoss(delta=1.0, reduction="mean")
        loss = criterion(pred, target)
        self.assertAlmostEqual(loss.item(), 0.8125, places=6)

        loss.backward()
        # d/dp: [0.5 / 2, -1.0 / 2] = [0.25, -0.5]
        self.assertAlmostEqual(pred.grad._flat[0], 0.25, places=6)
        self.assertAlmostEqual(pred.grad._flat[1], -0.5, places=6)

    def test_sum_reduction_and_custom_delta(self):
        # diffs: [1.0, 3.0] with delta=2.0
        # 1.0 <= 2.0 -> 0.5 * 1.0^2 = 0.5
        # 3.0 > 2.0  -> 2.0 * (3.0 - 1.0) = 4.0
        pred = Tensor([2.0, 5.0], requires_grad=True)
        target = Tensor([1.0, 2.0], requires_grad=True)
        criterion = HuberLoss(delta=2.0, reduction="sum")
        loss = criterion(pred, target)
        self.assertAlmostEqual(loss.item(), 4.5, places=6)

        loss.backward()
        self.assertAlmostEqual(pred.grad._flat[0], 1.0, places=6)
        self.assertAlmostEqual(pred.grad._flat[1], 2.0, places=6)
        self.assertAlmostEqual(target.grad._flat[0], -1.0, places=6)
        self.assertAlmostEqual(target.grad._flat[1], -2.0, places=6)

    def test_boundary_continuity(self):
        criterion = HuberLoss(delta=1.5, reduction="sum")
        loss = criterion(Tensor([2.5]), Tensor([1.0]))
        # 0.5 * 1.5^2 == 1.5 * (1.5 - 0.75) == 1.125
        self.assertAlmostEqual(loss.item(), 1.125, places=6)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            HuberLoss(delta=0.0)
        with self.assertRaises(ValueError):
            HuberLoss(delta=-1.0)
        with self.assertRaises(ValueError):
            HuberLoss(reduction="none")
        with self.assertRaises(ValueError):
            HuberLoss()(Tensor([1.0, 2.0]), Tensor([1.0]))


if __name__ == "__main__":
    unittest.main()
