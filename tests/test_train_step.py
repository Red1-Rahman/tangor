from __future__ import annotations

from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from torch import nn

from tangor.config import TrainStepConfig
from tangor.train.checkpoint import load_adapter_state, save_adapter_state
from tangor.train.fsdp_runner import train_step


def make_model() -> nn.Linear:
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    return model


@pytest.mark.parametrize("checkpointing", [False, True])
def test_accumulation_matches_full_batch(checkpointing: bool) -> None:
    model = make_model()
    expected = make_model()
    inputs = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    targets = torch.tensor([[2.0], [1.0], [0.0], [3.0]])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    reference = torch.optim.SGD(expected.parameters(), lr=0.01)
    loss = nn.MSELoss()
    result = train_step(
        model, optimizer, [(inputs[:2], targets[:2]), (inputs[2:], targets[2:])],
        loss, TrainStepConfig(grad_accum_steps=2, activation_checkpointing=checkpointing),
    )
    reference_loss = loss(expected(inputs), targets)
    reference_loss.backward()
    reference.step()
    assert result.loss == pytest.approx(reference_loss.item())
    torch.testing.assert_close(model.weight, expected.weight)
    assert result.elapsed_seconds >= 0


@pytest.mark.parametrize("count", [0, -1])
def test_config_rejects_invalid_count(count: int) -> None:
    with pytest.raises(ValidationError):
        TrainStepConfig(grad_accum_steps=count)


def test_rejects_unequal_batches_without_mutating_weights() -> None:
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="same nonzero"):
        train_step(model, optimizer, [(torch.ones(1, 1), torch.ones(1, 1)),
                                     (torch.ones(2, 1), torch.ones(2, 1))],
                   nn.MSELoss(), TrainStepConfig(grad_accum_steps=2))
    assert model.weight.item() == 1.0


def test_nonfinite_loss_does_not_update_and_clears_gradients() -> None:
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    inputs = torch.ones(1, 1)
    with pytest.raises(ValueError, match="finite scalar"):
        train_step(model, optimizer, [(inputs, inputs), (inputs, inputs * float("nan"))],
                   nn.MSELoss(), TrainStepConfig(grad_accum_steps=2))
    assert model.weight.item() == 1.0
    assert model.weight.grad is None


def test_training_checkpoint_restore_integration(tmp_path: Path) -> None:
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    inputs = torch.tensor([[2.0]])
    targets = torch.tensor([[0.0]])
    train_step(model, optimizer, [(inputs, targets)], nn.MSELoss(), TrainStepConfig())
    path = tmp_path / "adapter.pt"
    save_adapter_state(path, model.state_dict())
    restored = make_model()
    restored.load_state_dict(load_adapter_state(path))
    torch.testing.assert_close(restored(inputs), model(inputs))


def test_rejects_count_and_target_shape_mismatches() -> None:
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    inputs = torch.ones(2, 1)
    with pytest.raises(ValueError, match="microbatch count"):
        train_step(model, optimizer, [(inputs, inputs)], nn.MSELoss(),
                   TrainStepConfig(grad_accum_steps=2))
    with pytest.raises(ValueError, match="targets must match"):
        train_step(model, optimizer, [(inputs, torch.ones(1, 1))], nn.MSELoss(),
                   TrainStepConfig())
    assert model.weight.item() == 1.0


def test_rejects_non_scalar_loss() -> None:
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    inputs = torch.ones(2, 1)
    with pytest.raises(ValueError, match="finite scalar"):
        train_step(model, optimizer, [(inputs, inputs)], nn.MSELoss(reduction="none"),
                   TrainStepConfig())
    assert model.weight.grad is None
