import unittest

from microtorch import (
    ELU,
    GELU,
    LeakyReLU,
    Mish,
    ReLU,
    Sigmoid,
    SiLU,
    Softplus,
    Tanh,
    Tensor,
)


class TestActivationGradChecks(unittest.TestCase):
    def _assert_matches_finite_diff(self, act_fn, inputs):
        eps = 1e-6
        x = Tensor(list(inputs), requires_grad=True)
        out = act_fn(x).sum()
        out.backward()

        for idx in range(len(inputs)):
            x_plus = list(inputs)
            x_minus = list(inputs)
            x_plus[idx] += eps
            x_minus[idx] -= eps
            fp = act_fn(Tensor(x_plus)).sum().item()
            fm = act_fn(Tensor(x_minus)).sum().item()
            fd = (fp - fm) / (2.0 * eps)
            self.assertAlmostEqual(x.grad._flat[idx], fd, places=4)

    def test_all_activations_against_finite_differences(self):
        # Avoid x == 0.0 kink points for piecewise-linear activations
        sample = [-1.4, -0.35, 0.45, 1.6]
        for layer in (
            ReLU(),
            Sigmoid(),
            Tanh(),
            SiLU(),
            GELU(),
            LeakyReLU(negative_slope=0.1),
            ELU(alpha=1.0),
            Softplus(),
            Mish(),
        ):
            with self.subTest(layer=type(layer).__name__):
                self._assert_matches_finite_diff(layer, sample)


if __name__ == "__main__":
    unittest.main()
