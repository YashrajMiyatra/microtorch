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


