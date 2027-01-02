"""Metrics for comparing aligned reference and candidate model outputs."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional


def mean_kl_divergence(reference_logits: torch.Tensor, candidate_logits: torch.Tensor) -> float:
    """Return mean KL(reference || candidate) over aligned token positions.

    The final dimension is the vocabulary. Callers must provide logits for the
    same prompts and token positions, without padding positions.
    """
    if reference_logits.shape != candidate_logits.shape or reference_logits.ndim < 2:
        raise ValueError("logits must have identical shapes and at least two dimensions")
    if reference_logits.numel() == 0:
        raise ValueError("logits must not be empty")
    if not torch.isfinite(reference_logits).all() or not torch.isfinite(candidate_logits).all():
        raise ValueError("logits must be finite")
    reference = functional.log_softmax(reference_logits.detach().double(), dim=-1)
    candidate = functional.log_softmax(candidate_logits.detach().double(), dim=-1)
    return float((reference.exp() * (reference - candidate)).sum(dim=-1).mean().item())


def perplexity(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Return perplexity for aligned logits and target token IDs.

    The caller is responsible for shifting causal language-model inputs and
    targets, and for excluding padding positions before calling this function.
    """
    if logits.ndim < 2 or targets.shape != logits.shape[:-1] or targets.numel() == 0:
        raise ValueError("targets must match all non-vocabulary logits dimensions")
    if targets.dtype != torch.long:
        raise ValueError("targets must have dtype torch.long")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must be finite")
    if (targets < 0).any() or (targets >= logits.shape[-1]).any():
        raise ValueError("target token IDs must be within the vocabulary")
    loss = functional.cross_entropy(logits.detach().double().reshape(-1, logits.shape[-1]),
                                    targets.reshape(-1))
    try:
        return math.exp(loss.item())
    except OverflowError:
        return math.inf
