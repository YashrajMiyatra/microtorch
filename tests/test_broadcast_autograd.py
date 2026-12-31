import unittest

from microtorch import Tensor


class TestBroadcastAutograd(unittest.TestCase):
    def test_shared_multi_axis_singleton_broadcast_matches_finite_difference(self):
        # Shared operand x with singleton dims (1, 3, 1) broadcast to (2, 3, 4) across two axes
        # and contributing along multiple graph paths.
        x_data = [[[0.35], [-1.2], [0.8]]]
        a_data = [
            [[1.0, -0.5, 0.25, 2.0], [0.3, 1.1, -0.7, 0.4], [-1.5, 0.6, 0.9, -0.2]],
            [[-0.4, 0.8, 1.2, -1.1], [2.0, -0.9, 0.5, 1.3], [0.7, -1.4, 0.2, 0.6]],
        ]
        b_data = [1.5, -0.75, 0.4, 2.25]  # shape (4,) -> broadcast across axes 0 and 1
        c_data = [[[0.5], [1.25], [-0.5]]]  # shape (1, 3, 1)

        def eval_fn(x_flat):
            x = Tensor(
                [[[v] for v in x_flat]],
                requires_grad=True,
            )
            a = Tensor(a_data, requires_grad=True)
            b = Tensor(b_data, requires_grad=True)
            c = Tensor(c_data, requires_grad=True)
            # Two separate paths using x, plus multi-axis singleton broadcasting
            path1 = (x * a) + b
            path2 = (x + c) * 1.5
            out = (path1 * path2 + x).sum()
            return out, x

        x0 = [0.35, -1.2, 0.8]
        out, x_tensor = eval_fn(x0)
        self.assertEqual(out.shape, ())
        out.backward()

        eps = 1e-6
        for idx in range(len(x0)):
            x_plus = list(x0)
            x_minus = list(x0)
            x_plus[idx] += eps
            x_minus[idx] -= eps
            f_plus, _ = eval_fn(x_plus)
            f_minus, _ = eval_fn(x_minus)
            fd_grad = (f_plus.item() - f_minus.item()) / (2.0 * eps)
            self.assertAlmostEqual(x_tensor.grad._flat[idx], fd_grad, places=5)

    def test_left_and_right_singleton_outer_broadcasting(self):
        # (2, 1) and (1, 3) -> (2, 3) for add, sub, mul, div, and scalar-on-left
        u = Tensor([[2.0], [4.0]], requires_grad=True)
        v = Tensor([[1.0, 2.0, 5.0]], requires_grad=True)
        z = (u + v) * (10.0 / v) - (u * v)
        loss = z.sum()
        loss.backward()

        self.assertEqual(z.shape, (2, 3))
        self.assertEqual(u.grad.shape, (2, 1))
        self.assertEqual(v.grad.shape, (1, 3))

        eps = 1e-6
        for i in range(2):
            u_plus_data = [[2.0 + eps], [4.0]] if i == 0 else [[2.0], [4.0 + eps]]
            u_minus_data = [[2.0 - eps], [4.0]] if i == 0 else [[2.0], [4.0 - eps]]
            fp = ((Tensor(u_plus_data) + Tensor(v.data)) * (10.0 / Tensor(v.data)) - (Tensor(u_plus_data) * Tensor(v.data))).sum().item()
            fm = ((Tensor(u_minus_data) + Tensor(v.data)) * (10.0 / Tensor(v.data)) - (Tensor(u_minus_data) * Tensor(v.data))).sum().item()
            self.assertAlmostEqual(u.grad._flat[i], (fp - fm) / (2.0 * eps), places=5)

        for j in range(3):
            v_plus = [list(v.data[0])]
            v_minus = [list(v.data[0])]
            v_plus[0][j] += eps
            v_minus[0][j] -= eps
            fp = ((Tensor(u.data) + Tensor(v_plus)) * (10.0 / Tensor(v_plus)) - (Tensor(u.data) * Tensor(v_plus))).sum().item()
            fm = ((Tensor(u.data) + Tensor(v_minus)) * (10.0 / Tensor(v_minus)) - (Tensor(u.data) * Tensor(v_minus))).sum().item()
            self.assertAlmostEqual(v.grad._flat[j], (fp - fm) / (2.0 * eps), places=5)

    def test_incompatible_shapes_raise(self):
        with self.assertRaises(ValueError):
            _ = Tensor([[1.0, 2.0]]) + Tensor([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            _ = Tensor([[1.0, 2.0]]) * Tensor([1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
