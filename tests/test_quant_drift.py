from __future__ import annotations

import math

import pytest
import torch

from tangor.quant.drift_eval import mean_kl_divergence, perplexity


def test_kl_direction_and_identical_logits() -> None:
    reference = torch.log(torch.tensor([[0.8, 0.2]], dtype=torch.float64))
    candidate = torch.log(torch.tensor([[0.5, 0.5]], dtype=torch.float64))
    assert mean_kl_divergence(reference, reference) == pytest.approx(0.0, abs=1e-12)
    assert mean_kl_divergence(reference, candidate) == pytest.approx(
        0.8 * math.log(1.6) + 0.2 * math.log(0.4)
    )


def test_perplexity_for_uniform_predictions() -> None:
    assert perplexity(torch.zeros(2, 4), torch.tensor([0, 3])) == pytest.approx(4.0)


def test_metrics_reject_unaligned_or_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="identical shapes"):
        mean_kl_divergence(torch.zeros(1, 2), torch.zeros(2, 2))
    with pytest.raises(ValueError, match="finite"):
        mean_kl_divergence(torch.tensor([[float('nan'), 0.0]]), torch.zeros(1, 2))
    with pytest.raises(ValueError, match="vocabulary"):
        perplexity(torch.zeros(1, 2), torch.tensor([2]))
