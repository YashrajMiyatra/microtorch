"""
MicroTorch Learning Rate Schedulers: StepLR, ExponentialLR, and CosineAnnealingLR.
"""

from __future__ import annotations
import math
from typing import List
from .optim import Optimizer


class LRScheduler:
    """Base class for all learning rate schedulers."""

    def __init__(self, optimizer: Optimizer, last_epoch: int = -1) -> None:
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.last_epoch = last_epoch
        self.step()

    def get_lr(self) -> float:
        raise NotImplementedError

    def step(self) -> None:
        self.last_epoch += 1
        new_lr = self.get_lr()
        self.optimizer.lr = new_lr


class StepLR(LRScheduler):
    """Decays the learning rate of each parameter group by gamma every step_size epochs."""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1, last_epoch: int = -1) -> None:
        self.step_size = step_size
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        if self.last_epoch == 0:
            return self.base_lr
        if self.last_epoch % self.step_size == 0:
            return self.optimizer.lr * self.gamma
        return self.optimizer.lr


class ExponentialLR(LRScheduler):
    """Decays the learning rate of each parameter group by gamma every epoch."""

    def __init__(self, optimizer: Optimizer, gamma: float, last_epoch: int = -1) -> None:
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        if self.last_epoch == 0:
            return self.base_lr
        return self.optimizer.lr * self.gamma


class CosineAnnealingLR(LRScheduler):
    """
    Set the learning rate using a cosine annealing schedule:
    eta_t = eta_min + 0.5 * (eta_max - eta_min) * (1 + cos(pi * t / T_max))
    """

    def __init__(self, optimizer: Optimizer, T_max: int, eta_min: float = 0.0, last_epoch: int = -1) -> None:
        self.T_max = T_max
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        if self.last_epoch == 0:
            return self.base_lr
        if self.last_epoch >= self.T_max:
            return self.eta_min
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1.0 + math.cos(math.pi * self.last_epoch / self.T_max))


class CosineAnnealingWarmupLR(LRScheduler):
    """
    Sets learning rate with linear warmup phase followed by cosine annealing decay:
    - Phase 1 (epoch < warmup_steps): linear increase from warmup_lr to base_lr.
    - Phase 2 (epoch >= warmup_steps): cosine decay from base_lr down to min_lr.
    """
    def __init__(
        self,
        optimizer: Optimizer,
        total_steps: int,
        warmup_steps: int,
        min_lr: float = 0.0,
        warmup_lr: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if total_steps <= warmup_steps:
            raise ValueError("total_steps must be strictly greater than warmup_steps")
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_lr = float(min_lr)
        self.warmup_lr = float(warmup_lr)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        if self.last_epoch < self.warmup_steps:
            progress = self.last_epoch / max(1, self.warmup_steps)
            return self.warmup_lr + progress * (self.base_lr - self.warmup_lr)
        elif self.last_epoch >= self.total_steps:
            return self.min_lr
        else:
            decay_epochs = self.total_steps - self.warmup_steps
            current_decay_epoch = self.last_epoch - self.warmup_steps
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * current_decay_epoch / decay_epochs))
            return self.min_lr + (self.base_lr - self.min_lr) * cosine_factor


class OneCycleLR(LRScheduler):
    """
    Sets the learning rate according to the 1cycle learning rate policy (Smith, 2018).
    Cycles learning rate from initial_lr to max_lr via cosine annealing,
    then down to min_lr via cosine cooldown.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        max_lr: float,
        total_steps: int,
        pct_start: float = 0.3,
        div_factor: float = 25.0,
        final_div_factor: float = 1e4,
        last_epoch: int = -1,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be a positive integer")
        if not (0.0 < pct_start < 1.0):
            raise ValueError("pct_start must be in (0, 1)")
        if div_factor <= 0 or final_div_factor <= 0:
            raise ValueError("div_factor and final_div_factor must be positive")

        self.max_lr = float(max_lr)
        self.total_steps = int(total_steps)
        self.pct_start = float(pct_start)
        self.div_factor = float(div_factor)
        self.final_div_factor = float(final_div_factor)

        self.initial_lr = self.max_lr / self.div_factor
        self.min_lr = self.initial_lr / self.final_div_factor
        self.step_size_up = max(1, int(self.total_steps * self.pct_start))
        self.step_size_down = self.total_steps - self.step_size_up

        optimizer.lr = self.initial_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        if self.last_epoch < self.step_size_up:
            progress = self.last_epoch / self.step_size_up
            return self.initial_lr + (self.max_lr - self.initial_lr) * 0.5 * (1.0 - math.cos(math.pi * progress))
        elif self.last_epoch >= self.total_steps:
            return self.min_lr
        else:
            progress = (self.last_epoch - self.step_size_up) / max(1, self.step_size_down)
            return self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


class ReduceLROnPlateau:
    """
    Reduces learning rate when a monitored metric has stopped improving.
    Supports 'min'/'max' modes, relative/absolute thresholds, patience, and cooldown.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        mode: str = "min",
        factor: float = 0.1,
        patience: int = 10,
        threshold: float = 1e-4,
        threshold_mode: str = "rel",
        cooldown: int = 0,
        min_lr: float = 0.0,
        eps: float = 1e-8,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got '{mode}'")
        if not (0.0 < factor < 1.0):
            raise ValueError(f"factor must be in (0, 1), got {factor}")
        if patience < 0 or cooldown < 0:
            raise ValueError("patience and cooldown must be non-negative")
        if threshold_mode not in ("rel", "abs"):
            raise ValueError(f"threshold_mode must be 'rel' or 'abs', got '{threshold_mode}'")

        self.optimizer = optimizer
        self.mode = mode
        self.factor = float(factor)
        self.patience = int(patience)
        self.threshold = float(threshold)
        self.threshold_mode = threshold_mode
        self.cooldown = int(cooldown)
        self.min_lr = float(min_lr)
        self.eps = float(eps)

        self.best: float = float("inf") if mode == "min" else float("-inf")
        self.num_bad_epochs: int = 0
        self.cooldown_counter: int = 0
        self.last_epoch: int = 0

    def _is_better(self, current: float, best: float) -> bool:
        if best in (float("inf"), float("-inf")):
            return True
        if self.mode == "min" and self.threshold_mode == "rel":
            return current < best * (1.0 - self.threshold)
        if self.mode == "min" and self.threshold_mode == "abs":
            return current < best - self.threshold
        if self.mode == "max" and self.threshold_mode == "rel":
            return current > best * (1.0 + self.threshold)
        return current > best + self.threshold

    def step(self, metrics: float) -> float:
        current = float(metrics)
        self.last_epoch += 1

        if self._is_better(current, self.best):
            self.best = current
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.num_bad_epochs = 0
        elif self.num_bad_epochs > self.patience:
            old_lr = self.optimizer.lr
            new_lr = max(old_lr * self.factor, self.min_lr)
            if old_lr - new_lr > self.eps:
                self.optimizer.lr = new_lr
            self.cooldown_counter = self.cooldown
            self.num_bad_epochs = 0

        return self.optimizer.lr

    def get_last_lr(self) -> float:
        return self.optimizer.lr


class LinearLR(LRScheduler):
    """
    Decays or warms up the learning rate by linearly changing small multiplicative factor
    from start_factor to end_factor over total_iters steps.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        start_factor: float = 1.0 / 3.0,
        end_factor: float = 1.0,
        total_iters: int = 5,
        last_epoch: int = -1,
    ) -> None:
        if not (0.0 < start_factor <= 1.0):
            raise ValueError(f"start_factor must be in (0, 1], got {start_factor}")
        if not (0.0 <= end_factor <= 1.0):
            raise ValueError(f"end_factor must be in [0, 1], got {end_factor}")
        if total_iters < 1:
            raise ValueError(f"total_iters must be >= 1, got {total_iters}")

        self.start_factor = float(start_factor)
        self.end_factor = float(end_factor)
        self.total_iters = int(total_iters)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        if self.last_epoch == 0:
            return self.base_lr * self.start_factor
        if self.last_epoch >= self.total_iters:
            return self.base_lr * self.end_factor
        progress = self.last_epoch / self.total_iters
        factor = self.start_factor + (self.end_factor - self.start_factor) * progress
        return self.base_lr * factor


class MultiStepLR(LRScheduler):
    """Decays the learning rate of each parameter group by gamma at each milestone epoch."""

    def __init__(
        self,
        optimizer: Optimizer,
        milestones: List[int],
        gamma: float = 0.1,
        last_epoch: int = -1,
    ) -> None:
        if any(m < 0 for m in milestones):
            raise ValueError("milestones must be non-negative integers")
        if gamma < 0.0:
            raise ValueError(f"gamma must be non-negative, got {gamma}")

        self.milestones = sorted(milestones)
        self.gamma = float(gamma)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        if self.last_epoch == 0:
            return self.base_lr
        hits = sum(1 for m in self.milestones if m <= self.last_epoch)
        return self.base_lr * (self.gamma ** hits)


class ConstantLR(LRScheduler):
    """
    Multiplies learning rate by a constant factor until last_epoch reaches total_iters,
    then restores base_lr cleanly.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        factor: float = 1.0 / 3.0,
        total_iters: int = 5,
        last_epoch: int = -1,
    ) -> None:
        if not (0.0 <= factor <= 1.0):
            raise ValueError(f"factor must be in [0, 1], got {factor}")
        if total_iters < 0:
            raise ValueError(f"total_iters must be non-negative, got {total_iters}")

        self.factor = float(factor)
        self.total_iters = int(total_iters)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> float:
        if self.last_epoch < self.total_iters:
            return self.base_lr * self.factor
        return self.base_lr



