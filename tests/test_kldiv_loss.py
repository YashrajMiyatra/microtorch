import math
import unittest

from microtorch import KLDivLoss, Tensor


class TestKLDivLoss(unittest.TestCase):
    def test_prob_target_mean_and_batchmean_with_finite_diff(self):
        # log_pred = log([0.2, 0.8]), [0.5, 0.5]
        lp_data = [[math.log(0.2), math.log(0.8)], [math.log(0.5), math.log(0.5)]]
        tgt_data = [[0.25, 0.75], [0.5, 0.5]]

        lp = Tensor(lp_data, requires_grad=True)
        tgt = Tensor(tgt_data)

        loss_mean = KLDivLoss(reduction="mean")(lp, tgt)
        expected_sum = (
            0.25 * (math.log(0.25) - math.log(0.2))
            + 0.75 * (math.log(0.75) - math.log(0.8))
            + 0.5 * (math.log(0.5) - math.log(0.5))
            + 0.5 * (math.log(0.5) - math.log(0.5))
        )
        self.assertAlmostEqual(loss_mean.item(), expected_sum / 4.0, places=6)
        loss_mean.backward()

        eps = 1e-6
        flat0 = list(lp._flat)
        for idx in range(len(flat0)):
            p_plus = list(flat0)
            p_minus = list(flat0)
            p_plus[idx] += eps
            p_minus[idx] -= eps
            t_plus = Tensor([p_plus[:2], p_plus[2:]])
            t_minus = Tensor([p_minus[:2], p_minus[2:]])
            f_plus = KLDivLoss(reduction="mean")(t_plus, tgt).item()
            f_minus = KLDivLoss(reduction="mean")(t_minus, tgt).item()
            self.assertAlmostEqual(lp.grad._flat[idx], (f_plus - f_minus) / (2.0 * eps), places=5)

        loss_bm = KLDivLoss(reduction="batchmean")(Tensor(lp_data), tgt)
        self.assertAlmostEqual(loss_bm.item(), expected_sum / 2.0, places=6)

    def test_log_target_and_zero_target_entries(self):
        lp = Tensor([math.log(0.4), math.log(0.6)], requires_grad=True)
        log_tgt = Tensor([math.log(0.4), math.log(0.6)])
        self.assertAlmostEqual(KLDivLoss(reduction="sum", log_target=True)(lp, log_tgt).item(), 0.0, places=6)

        sparse_loss = KLDivLoss(reduction="sum")(lp, Tensor([0.0, 1.0]))
        self.assertAlmostEqual(sparse_loss.item(), -math.log(0.6), places=6)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            KLDivLoss(reduction="none")
        with self.assertRaises(ValueError):
            KLDivLoss()(Tensor([0.0, 0.0]), Tensor([-0.1, 1.1]))
        with self.assertRaises(ValueError):
            KLDivLoss()(Tensor([0.0, 0.0]), Tensor([1.0]))


if __name__ == "__main__":
    unittest.main()
