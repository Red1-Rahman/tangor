"""Validated, config-first inputs for baseline runs."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class RunConfig(BaseModel):
    """Common inputs shared by runs; reject misspelled keys."""

    model_config = ConfigDict(extra="forbid", strict=True)

    model_id: str = Field(min_length=1)
    precision: Literal["fp32", "fp16", "bf16", "int8", "int4", "nf4", "fp8"]
    seed: int = Field(default=82, ge=0)
    world_size: int = Field(default=1, gt=0)
    batch_size: int = Field(default=1, gt=0)
    seq_len: int = Field(default=128, gt=0)


def load_config(path: str | Path) -> RunConfig:
    """Load YAML safely and validate all supplied keys."""
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    return RunConfig.model_validate(data)


class TrainStepConfig(BaseModel):
    """Validated options for one gradient-accumulated training step."""

    model_config = ConfigDict(extra="forbid", strict=True)

    grad_accum_steps: int = Field(default=1, gt=0)
    activation_checkpointing: bool = False
