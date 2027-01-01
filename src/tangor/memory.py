"""Memory snapshots that are safe to use without CUDA."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MemorySnapshot:
    tag: str
    hardware: str
    allocated_mb: float
    reserved_mb: float
    peak_allocated_mb: float
    peak_reserved_mb: float


def capture_memory_snapshot(tag: str) -> MemorySnapshot:
    """Capture CUDA allocator counters in MiB, or zeros on CPU."""
    if not torch.cuda.is_available():
        return MemorySnapshot(tag, "cpu", 0.0, 0.0, 0.0, 0.0)
    device = torch.cuda.current_device()
    mib = 1024 * 1024
    return MemorySnapshot(
        tag, torch.cuda.get_device_name(device),
        torch.cuda.memory_allocated(device) / mib,
        torch.cuda.memory_reserved(device) / mib,
        torch.cuda.max_memory_allocated(device) / mib,
        torch.cuda.max_memory_reserved(device) / mib,
    )
