"""Save and restore tensor-only adapter state dictionaries."""

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch


def _validate_state(state: object) -> dict[str, torch.Tensor]:
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise ValueError("checkpoint must be a dictionary of string keys and tensors")
    return state


def save_adapter_state(path: str | Path, state: Mapping[str, torch.Tensor]) -> None:
    """Write tensor state atomically to an existing destination directory."""
    destination = Path(path)
    tensors = _validate_state(dict(state))
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = stream.name
            torch.save(tensors, stream)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def load_adapter_state(path: str | Path) -> dict[str, torch.Tensor]:
    """Load tensor-only state on CPU without allowing arbitrary pickle objects."""
    return _validate_state(torch.load(Path(path), map_location="cpu", weights_only=True))
