r"""Optimization and training helpers."""

__all__ = [
    "ExponentialMovingAverage",
    "get_optimizer",
    "safe_gd_step",
]

import math
import torch
import torch.nn as nn

from functools import partial
from heavyball import ForeachCachedDelayedPSGDKron
from torch import Tensor
from typing import Iterable, Optional, Sequence, Tuple

from .soap import SOAP


class ExponentialMovingAverage(torch.optim.swa_utils.AveragedModel):
    r"""Creates an exponential moving average (EMA) module.

    Arguments:
        module: The averaged module.
        decay: The exponential decay in [0, 1]. If :py:`None`, averaging is skipped.
    """

    def __init__(
        self,
        module: nn.Module,
        decay: Optional[float] = None,
    ):
        if decay is None:
            module = None
            multi_avg_fn = None
        else:
            multi_avg_fn = torch.optim.swa_utils.get_ema_multi_avg_fn(decay)

        super().__init__(
            model=module,
            multi_avg_fn=multi_avg_fn,
        )

    def update_parameters(self, module: nn.Module):
        if self.multi_avg_fn is None:
            self.module = module
        else:
            super().update_parameters(module)


def precond_prob_schedule(n, max_prob=1.0, min_prob=0.1, decay=0.999, flat_start=0):
    return max(min_prob, max_prob * decay ** max(n - flat_start, 0))


def get_optimizer(
    params: Iterable[nn.Parameter],
    optimizer: str = "soap",
    betas: Sequence[float] = (0.9, 0.999, 0.999),
    learning_rate: float = 1e-4,
    weight_decay: float = 0.0,
    scheduler: Optional[str] = None,
    update_steps: Optional[int] = None,
    warmup: Optional[int] = None,
    # SOAP & PSGD
    precondition_frequency: int = 16,
    precondition_size: int = 4096,
    merge_dims: bool = False,
    # Ignored
    name: str = None,
    grad_clip: Optional[float] = None,
    decay_start: Optional[int] = None,
    decay_end: Optional[int] = None,
    min_lr_ratio: Optional[float] = None,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    r"""Instantiates an optimizer and scheduler.

    Arguments:
        params: The optimized parameters.
        optimizer: The optimizer name.
        betas: Coefficients for gradient running average. The third one is only used for Shampoo in SOAP optimizer.
        learning_rate: The learning rate.
        weight_decay: The weight decay.
        scheduler: The scheduler name.
        update_steps: The total number of update steps.
        warmup: Number of linear warmup updates.
        decay_start: Update at which decay begins (defaults to the end of warmup).
        decay_end: Update at which decay stops (defaults to update_steps).
        min_lr_ratio: Final LR fraction (defaults to 1e-6 for exponential, zero otherwise).

    Returns:
        An optimizer/scheduler pair.
    """

    if optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            params=params,
            lr=learning_rate,
            betas=betas[:2],
            weight_decay=weight_decay,
        )
    elif optimizer == "soap":
        optimizer = SOAP(
            params,
            lr=learning_rate,
            betas=betas,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            max_precond_size=precondition_size,
            merge_dims=merge_dims,
        )
    elif optimizer == "psgd":
        optimizer = ForeachCachedDelayedPSGDKron(
            params,
            lr=learning_rate,
            beta=betas[0],
            weight_decay=weight_decay,
            preconditioner_update_probability=partial(
                precond_prob_schedule,
                min_prob=1 / precondition_frequency,
            ),
            max_size_triangular=precondition_size,
            merge_dims=merge_dims,
        )
    else:
        raise NotImplementedError()

    warmup = 0 if warmup is None else warmup
    decay_start = warmup if decay_start is None else decay_start
    decay_end = update_steps if decay_end is None else decay_end
    if min_lr_ratio is None:
        min_lr_ratio = 1e-6 if scheduler == "exponential" else 0.0

    if not 0 <= warmup <= decay_start:
        raise ValueError("Expected 0 <= warmup <= decay_start.")
    if scheduler is not None and (decay_end is None or decay_end <= decay_start):
        raise ValueError("Expected decay_end > decay_start.")
    if not 0 <= min_lr_ratio <= 1 or (scheduler == "exponential" and min_lr_ratio == 0):
        raise ValueError("min_lr_ratio must be in [0, 1] and positive for exponential decay.")

    if scheduler not in (None, "linear", "cosine", "exponential"):
        raise NotImplementedError()

    def lr_lambda(t):
        if t < warmup:
            return (t + 1) / (warmup + 1)
        if scheduler is None or t <= decay_start:
            return 1.0
        if t >= decay_end:
            return min_lr_ratio
        progress = (t - decay_start) / (decay_end - decay_start)
        if scheduler == "exponential":
            return min_lr_ratio ** progress
        if scheduler == "cosine":
            progress = (1 - math.cos(math.pi * progress)) / 2
        return min_lr_ratio + (1 - min_lr_ratio) * (1 - progress)

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def safe_gd_step(
    optimizer: torch.optim.Optimizer,
    grad_clip: Optional[float] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Tensor:
    r"""Applies a gradient descent (GD) optimization step.

    To prevent invalid parameters, steps are skipped if not-a-number (NaN) or infinite
    values are found in the gradient. This feature requires CPU-GPU synchronization,
    which could be a bottleneck for some applications.

    Arguments:
        optimizer: An optimizer.
        grad_clip: The maximum gradient norm. If :py:`None`, gradients are not clipped.
        scaler: A gradient scaler for AMP training. It is considered already applied.

    Returns:
        The unclipped gradient norm.
    """

    if scaler:
        scaler.unscale_(optimizer)

    params = [p for group in optimizer.param_groups for p in group["params"]]

    if grad_clip is None:
        norm = torch.linalg.vector_norm(
            torch.stack([
                torch.linalg.vector_norm(p.grad) for p in params if torch.is_tensor(p.grad)
            ])
        )
    else:
        norm = nn.utils.clip_grad_norm_(params, grad_clip)

    if scaler:
        scaler.step(optimizer)
        scaler.update()
    elif norm.isfinite():
        optimizer.step()

    optimizer.zero_grad()

    return norm.detach()
