import pytest
import torch

from tangor.train.checkpoint import load_adapter_state, save_adapter_state


def test_adapter_state_round_trip_and_replace(tmp_path):
    path = tmp_path / "adapter.pt"
    save_adapter_state(path, {"adapter.weight": torch.tensor([1.0])})
    save_adapter_state(path, {"adapter.weight": torch.tensor([2.0])})
    state = load_adapter_state(path)
    assert state["adapter.weight"].device.type == "cpu"
    assert state["adapter.weight"].tolist() == [2.0]
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_state_does_not_replace_checkpoint(tmp_path):
    path = tmp_path / "adapter.pt"
    save_adapter_state(path, {"weight": torch.tensor([1])})
    with pytest.raises(ValueError):
        save_adapter_state(path, {"weight": "invalid"})
    assert load_adapter_state(path)["weight"].item() == 1


def test_load_rejects_non_tensor_values(tmp_path):
    path = tmp_path / "invalid.pt"
    torch.save({"weight": 42}, path)
    with pytest.raises(ValueError):
        load_adapter_state(path)
