"""
MicroTorch Optimizers: SGD (with Momentum), Adam, and AdamW.
"""

from __future__ import annotations
import math
from typing import List, Tuple, Optional, Any
from .tensor import Tensor
from .nn import Parameter


class Optimizer:
    def __init__(self, params: List[Parameter], lr: float) -> None:
        self.params = params
        self.lr = lr

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic Gradient Descent with optional momentum."""

    def __init__(self, params: List[Parameter], lr: float = 0.01, momentum: float = 0.0) -> None:
        super().__init__(params, lr)
        self.momentum = momentum
        self.velocities = [[0.0] * len(p._flat) for p in self.params]

    def step(self) -> None:
        for p, v in zip(self.params, self.velocities):
            if p.grad is None:
                continue
            for i in range(len(p._flat)):
                grad = p.grad._flat[i]
                if self.momentum > 0.0:
                    v[i] = self.momentum * v[i] + grad
                    p._flat[i] -= self.lr * v[i]
                else:
                    p._flat[i] -= self.lr * grad


class Adam(Optimizer):
    """Adam Optimizer (Adaptive Moment Estimation)."""

    def __init__(
        self,
        params: List[Parameter],
        lr: float = 0.001,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        super().__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.m = [[0.0] * len(p._flat) for p in self.params]
        self.v = [[0.0] * len(p._flat) for p in self.params]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            m = self.m[idx]
            v = self.v[idx]
            for i in range(len(p._flat)):
                grad = p.grad._flat[i]
                # Update biased 1st and 2nd moment estimates
                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * grad
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * (grad ** 2)

                # Compute bias-corrected moments
                m_hat = m[i] / (1.0 - (self.beta1 ** self.t))
                v_hat = v[i] / (1.0 - (self.beta2 ** self.t))

                # Update parameter
                p._flat[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)


class AdamW(Optimizer):
    """AdamW Optimizer with decoupled weight decay."""

    def __init__(
        self,
        params: List[Parameter],
        lr: float = 0.001,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [[0.0] * len(p._flat) for p in self.params]
        self.v = [[0.0] * len(p._flat) for p in self.params]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            m = self.m[idx]
            v = self.v[idx]
            for i in range(len(p._flat)):
                grad = p.grad._flat[i]
                # Decoupled weight decay
                if self.weight_decay != 0.0:
                    p._flat[i] -= self.lr * self.weight_decay * p._flat[i]

                # Update biased 1st and 2nd moment estimates
                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * grad
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * (grad ** 2)

                # Compute bias-corrected moments
                m_hat = m[i] / (1.0 - (self.beta1 ** self.t))
                v_hat = v[i] / (1.0 - (self.beta2 ** self.t))

                # Update parameter
                p._flat[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)


class Adagrad(Optimizer):
    """
    Adagrad Optimizer (Duchi et al., 2011).
    Adapts learning rate per parameter by dividing by root of accumulated squared gradients:
    G_t = G_{t-1} + g_t^2
    theta_t = theta_{t-1} - (lr / (sqrt(G_t) + eps)) * (g_t + weight_decay * theta_{t-1})
    """

    def __init__(
        self,
        params: List[Parameter],
        lr: float = 0.01,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        initial_accumulator_value: float = 0.0,
        eps: float = 1e-10,
    ) -> None:
        super().__init__(params, lr)
        self.lr_decay = lr_decay
        self.weight_decay = weight_decay
        self.initial_accumulator_value = initial_accumulator_value
        self.eps = eps
        self.state_sum = [
            [initial_accumulator_value] * len(p._flat) for p in self.params
        ]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        clr = self.lr / (1.0 + (self.t - 1) * self.lr_decay)
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            state = self.state_sum[idx]
            for i in range(len(p._flat)):
                grad = p.grad._flat[i]
                if self.weight_decay != 0.0:
                    grad += self.weight_decay * p._flat[i]
                state[i] += grad * grad
                std = math.sqrt(state[i]) + self.eps
                p._flat[i] -= clr * grad / std


class RMSprop(Optimizer):
    """
    RMSprop Optimizer (Tieleman & Hinton, 2012).
    Maintains a moving average of squared gradients, with optional momentum and
    centered variance normalization.
    """

    def __init__(
        self,
        params: List[Parameter],
        lr: float = 0.01,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not (0.0 <= alpha < 1.0):
            raise ValueError(f"Invalid alpha value: {alpha}")

        super().__init__(params, lr)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.momentum = float(momentum)
        self.centered = bool(centered)

        self.square_avg = [[0.0] * len(p._flat) for p in self.params]
        self.grad_avg = [[0.0] * len(p._flat) for p in self.params] if self.centered else None
        self.momentum_buffer = [[0.0] * len(p._flat) for p in self.params] if self.momentum > 0.0 else None

    def step(self) -> None:
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            sq_avg = self.square_avg[idx]
            g_avg = self.grad_avg[idx] if self.grad_avg is not None else None
            buf = self.momentum_buffer[idx] if self.momentum_buffer is not None else None

            for i in range(len(p._flat)):
                grad = p.grad._flat[i]
                if self.weight_decay != 0.0:
                    grad += self.weight_decay * p._flat[i]

                sq_avg[i] = self.alpha * sq_avg[i] + (1.0 - self.alpha) * (grad * grad)

                if self.centered and g_avg is not None:
                    g_avg[i] = self.alpha * g_avg[i] + (1.0 - self.alpha) * grad
                    avg = sq_avg[i] - g_avg[i] * g_avg[i]
                    denom = math.sqrt(max(0.0, avg)) + self.eps
                else:
                    denom = math.sqrt(sq_avg[i]) + self.eps

                if self.momentum > 0.0 and buf is not None:
                    buf[i] = self.momentum * buf[i] + grad / denom
                    p._flat[i] -= self.lr * buf[i]
                else:
                    p._flat[i] -= self.lr * (grad / denom)


class NAdam(Optimizer):
    """
    Nesterov-accelerated Adaptive Moment Estimation (Dozat, 2016).
    Incorporates Nesterov momentum lookahead into Adam's bias-corrected first moment:
    m_nesterov = mu_{t+1} * m_hat_next + (1 - mu_t) * g_hat_t
    """

    def __init__(
        self,
        params: List[Parameter],
        lr: float = 0.002,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum_decay: float = 0.004,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid beta parameters: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")

        super().__init__(params, lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.momentum_decay = float(momentum_decay)

        self.m = [[0.0] * len(p._flat) for p in self.params]
        self.v = [[0.0] * len(p._flat) for p in self.params]
        self.t = 0
        self.mu_product = 1.0

    def step(self) -> None:
        self.t += 1
        mu_t = self.beta1 * (1.0 - 0.5 * (0.96 ** (self.t * self.momentum_decay)))
        mu_next = self.beta1 * (1.0 - 0.5 * (0.96 ** ((self.t + 1) * self.momentum_decay)))
        self.mu_product *= mu_t
        mu_prod_next = self.mu_product * mu_next

        bias_corr2 = 1.0 - (self.beta2 ** self.t)

        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            m = self.m[idx]
            v = self.v[idx]
            for i in range(len(p._flat)):
                grad = p.grad._flat[i]
                if self.weight_decay != 0.0:
                    grad += self.weight_decay * p._flat[i]

                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * grad
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * (grad * grad)

                m_hat = (mu_next * m[i]) / (1.0 - mu_prod_next) + ((1.0 - mu_t) * grad) / (
                    1.0 - self.mu_product
                )
                v_hat = v[i] / bias_corr2

                p._flat[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)


class Adamax(Optimizer):
    """
    Adamax Optimizer (Kingma & Ba, 2015).
    Infinity-norm variant of Adam using exponentially weighted infinity norm:
    u_t = max(beta2 * u_{t-1}, |g_t|)
    theta_t = theta_{t-1} - (lr / (1 - beta1^t)) * (m_t / (u_t + eps))
    """

    def __init__(
        self,
        params: List[Parameter],
        lr: float = 0.002,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid beta parameters: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")

        super().__init__(params, lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)

        self.m = [[0.0] * len(p._flat) for p in self.params]
        self.u = [[0.0] * len(p._flat) for p in self.params]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        bias_corr1 = 1.0 - (self.beta1 ** self.t)
        step_size = self.lr / bias_corr1

        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            m = self.m[idx]
            u = self.u[idx]
            for i in range(len(p._flat)):
                grad = p.grad._flat[i]
                if self.weight_decay != 0.0:
                    grad += self.weight_decay * p._flat[i]

                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * grad
                u[i] = max(self.beta2 * u[i], abs(grad))
                p._flat[i] -= step_size * m[i] / (u[i] + self.eps)


class RAdam(Optimizer):
    """
    Rectified Adam Optimizer (Liu et al., 2019).
    Adapts adaptive learning rate variance dynamically using a rectification term
    r_t when the approximated SMA length rho_t > 5, falling back to unadapted momentum otherwise.
    """

    def __init__(
        self,
        params: List[Parameter],
        lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid beta parameters: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")

        super().__init__(params, lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)

        self.m = [[0.0] * len(p._flat) for p in self.params]
        self.v = [[0.0] * len(p._flat) for p in self.params]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        beta1_t = self.beta1 ** self.t
        beta2_t = self.beta2 ** self.t
        rho_inf = 2.0 / (1.0 - self.beta2) - 1.0
        rho_t = rho_inf - (2.0 * self.t * beta2_t) / (1.0 - beta2_t)

        use_rect = rho_t > 5.0
        if use_rect:
            rect = math.sqrt(
                ((rho_t - 4.0) * (rho_t - 2.0) * rho_inf)
                / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t)
            )
            step_size = self.lr * rect / (1.0 - beta1_t)
            denom_corr = math.sqrt(1.0 - beta2_t)
        else:
            step_size = self.lr / (1.0 - beta1_t)

        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            m = self.m[idx]
            v = self.v[idx]
            for i in range(len(p._flat)):
                grad = p.grad._flat[i]
                if self.weight_decay != 0.0:
                    grad += self.weight_decay * p._flat[i]

                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * grad
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * (grad * grad)

                if use_rect:
                    v_hat_sqrt = math.sqrt(v[i]) / denom_corr
                    p._flat[i] -= step_size * m[i] / (v_hat_sqrt + self.eps)
                else:
                    p._flat[i] -= step_size * m[i]


def clip_grad_norm_(parameters: List[Parameter], max_norm: float, norm_type: float = 2.0) -> float:
    """
    Clips gradient norm of an iterable of parameters.
    The norm is computed over all gradients together, as if they were concatenated into a single vector.
    Gradients are modified in-place.
    Returns total norm.
    """
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return 0.0

    max_norm = float(max_norm)
    norm_type = float(norm_type)

    if math.isinf(norm_type):
        total_norm = max(max(abs(g) for g in p.grad._flat) for p in params)
    else:
        total_norm = 0.0
        for p in params:
            for g in p.grad._flat:
                total_norm += abs(g) ** norm_type
        total_norm = total_norm ** (1.0 / norm_type)

    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for p in params:
            for i in range(len(p.grad._flat)):
                p.grad._flat[i] *= clip_coef

    return total_norm


def clip_grad_value_(parameters: List[Parameter], clip_value: float) -> None:
    """
    Clips gradient values of parameters at specified value in-place:
    grad is clamped to [-clip_value, clip_value].
    """
    clip_value = abs(float(clip_value))
    for p in parameters:
        if p.grad is None:
            continue
        for i in range(len(p.grad._flat)):
            p.grad._flat[i] = max(-clip_value, min(clip_value, p.grad._flat[i]))


class GradientAccumulator:
    """
    Utility wrapper that accumulates gradients across multiple micro-batches
    before executing an optimizer step and resetting gradients.
    
    This enables training with virtually enlarged effective batch sizes
    without increasing peak memory usage.
    """
    def __init__(
        self,
        optimizer: Optimizer,
        accumulation_steps: int = 4,
        max_norm: Optional[float] = None,
    ) -> None:
        if accumulation_steps < 1:
            raise ValueError(f"accumulation_steps must be at least 1, got {accumulation_steps}")
        self.optimizer = optimizer
        self.accumulation_steps = int(accumulation_steps)
        self.max_norm = float(max_norm) if max_norm is not None else None
        self.step_count = 0

    def accumulate(self, loss: Tensor) -> bool:
        """
        Scales loss by 1/accumulation_steps, invokes backward(), and conditionally steps
        the optimizer when accumulation_steps micro-steps are reached.
        
        Returns:
            bool: True if an optimizer update was performed, False otherwise.
        """
        scaled_loss = loss / float(self.accumulation_steps)
        scaled_loss.backward()
        self.step_count += 1

        if self.step_count % self.accumulation_steps == 0:
            if self.max_norm is not None:
                clip_grad_norm_(self.optimizer.params, self.max_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
            return True
        return False

    def flush(self) -> bool:
        """
        Executes optimizer step on any remaining uncommitted gradients and resets step count.
        
        Returns:
            bool: True if an uncommitted gradient step was executed, False if nothing was pending.
        """
        remainder = self.step_count % self.accumulation_steps
        if remainder != 0:
            if self.max_norm is not None:
                clip_grad_norm_(self.optimizer.params, self.max_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.step_count = 0
            return True
        return False

    def zero_grad(self) -> None:
        """Zeros gradients on underlying optimizer parameters and resets step count."""
        self.optimizer.zero_grad()
        self.step_count = 0


class GradScaler:
    """
    Dynamic Loss Scaler for training stability and numerical precision management.
    Multiplies loss by scale factor before backward pass, then unscales gradients,
    checking for inf/nan gradients and dynamically adjusting scale.
    """
    def __init__(
        self,
        init_scale: float = 65536.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
    ) -> None:
        if init_scale <= 0:
            raise ValueError(f"init_scale must be positive, got {init_scale}")
        if growth_factor <= 1.0:
            raise ValueError(f"growth_factor must be > 1.0, got {growth_factor}")
        if not (0.0 < backoff_factor < 1.0):
            raise ValueError(f"backoff_factor must be in (0, 1), got {backoff_factor}")
        if growth_interval < 1:
            raise ValueError(f"growth_interval must be >= 1, got {growth_interval}")

        self._scale = float(init_scale)
        self.growth_factor = float(growth_factor)
        self.backoff_factor = float(backoff_factor)
        self.growth_interval = int(growth_interval)
        self._growth_tracker = 0
        self._found_inf = False

    def scale(self, loss: Tensor) -> Tensor:
        """Scales loss by current scale factor for safe backward propagation."""
        return loss * self._scale

    def unscale_(self, optimizer: Optimizer) -> bool:
        """
        Divides parameter gradients by scale factor in-place.
        Returns True if all gradients are finite, False if inf/nan was encountered.
        """
        inv_scale = 1.0 / self._scale
        found_inf = False

        for p in optimizer.params:
            if p.grad is None:
                continue
            for i, val in enumerate(p.grad._flat):
                if math.isnan(val) or math.isinf(val):
                    found_inf = True
                    break
            if found_inf:
                break

        if not found_inf:
            for p in optimizer.params:
                if p.grad is None:
                    continue
                for i in range(len(p.grad._flat)):
                    p.grad._flat[i] *= inv_scale

        self._found_inf = found_inf
        return not found_inf

    def step(self, optimizer: Optimizer) -> bool:
        """
        Unscales gradients and executes optimizer.step() if no inf/nan was found.
        Returns True if step was executed, False if skipped due to overflow.
        """
        finite = self.unscale_(optimizer)
        if finite:
            optimizer.step()
            return True
        return False

    def update(self) -> None:
        """
        Dynamically updates loss scale factor based on gradient check results.
        Decreases scale if overflow occurred; increases scale after consecutive clean intervals.
        """
        if self._found_inf:
            self._scale *= self.backoff_factor
            self._growth_tracker = 0
        else:
            self._growth_tracker += 1
            if self._growth_tracker >= self.growth_interval:
                self._scale *= self.growth_factor
                self._growth_tracker = 0
        self._found_inf = False

    def get_scale(self) -> float:
        """Returns the current loss scale factor."""
        return self._scale



