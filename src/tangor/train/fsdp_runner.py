"""Device-neutral training primitives for local and distributed models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.checkpoint import checkpoint

from tangor.config import TrainStepConfig


@dataclass(frozen=True)
class StepResult:
    """Mean microbatch loss and elapsed wall-clock seconds."""

    loss: float
    elapsed_seconds: float


def train_step(
    model: nn.Module,
    optimizer: Optimizer,
    batches: Sequence[tuple[Tensor, Tensor]],
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    config: TrainStepConfig,
) -> StepResult:
    """Apply one optimizer step over equal-sized microbatches.

    The caller owns distributed initialization, device placement and training mode.
    Loss functions must return scalar means over their microbatch.
    """
    if len(batches) != config.grad_accum_steps:
        raise ValueError("microbatch count must equal grad_accum_steps")
    sizes = [inputs.shape[0] if inputs.ndim else 0 for inputs, _ in batches]
    if not sizes or sizes[0] == 0 or any(size != sizes[0] for size in sizes):
        raise ValueError("microbatches must have the same nonzero batch size")
    if any(target.ndim == 0 or target.shape[0] != sizes[0] for _, target in batches):
        raise ValueError("targets must match the microbatch size")

    start = perf_counter()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    try:
        for inputs, targets in batches:
            output = (
                checkpoint(model, inputs, use_reentrant=False)
                if config.activation_checkpointing
                else model(inputs)
            )
            loss = loss_fn(output, targets)
            if loss.ndim != 0 or not bool(torch.isfinite(loss).item()):
                raise ValueError("loss must be a finite scalar")
            (loss / config.grad_accum_steps).backward()
            total_loss += loss.detach().item()
        optimizer.step()
    except (ValueError, RuntimeError):
        optimizer.zero_grad(set_to_none=True)
        raise
    return StepResult(total_loss / config.grad_accum_steps, perf_counter() - start)
