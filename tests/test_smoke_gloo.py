"""Exercise a real two-rank CPU collective without model downloads."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch.distributed as dist


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable"
)
def test_two_rank_gloo(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    script.write_text(
        "import sys\n"
        "import torch\n"
        "import torch.distributed as d\n"
        "print('initializing process group', flush=True)\n"
        "d.init_process_group('gloo', init_method=sys.argv[1], "
        "rank=int(sys.argv[2]), world_size=2)\n"
        "print('running collective', flush=True)\n"
        "x = torch.tensor([int(sys.argv[2]) + 1])\n"
        "d.all_reduce(x)\n"
        "assert x.item() == 3\n"
        "from tangor.config import TrainStepConfig\n"
        "from tangor.train.fsdp_runner import train_step\n"
        "print('initializing DDP', flush=True)\n"
        "model = torch.nn.Linear(1, 1, bias=False)\n"
        "torch.nn.init.zeros_(model.weight)\n"
        "model = torch.nn.parallel.DistributedDataParallel(model)\n"
        "optimizer = torch.optim.SGD(model.parameters(), lr=0.1)\n"
        "inputs = torch.ones(1, 1)\n"
        "targets = torch.tensor([[float(sys.argv[2])]])\n"
        "print('running training step', flush=True)\n"
        "train_step(model, optimizer, [(inputs, targets)], torch.nn.MSELoss(), TrainStepConfig())\n"
        "assert torch.allclose(model.module.weight, torch.tensor([[0.1]]))\n"
        "d.destroy_process_group()\n"
        "print('finished', flush=True)\n",
        encoding="utf-8",
    )
    rendezvous = (tmp_path / "rendezvous").resolve().as_uri()
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    if sys.platform == "darwin":
        # Hostname resolution on macOS runners may select an unusable interface.
        env["GLOO_SOCKET_IFNAME"] = "lo0"

    processes: list[subprocess.Popen[bytes]] = []
    logs = [tmp_path / f"rank-{rank}.log" for rank in range(2)]
    error: str | None = None
    try:
        for rank, log_path in enumerate(logs):
            with log_path.open("wb") as log:
                processes.append(
                    subprocess.Popen(
                        [sys.executable, str(script), rendezvous, str(rank)],
                        env=env, stdout=log, stderr=subprocess.STDOUT,
                    )
                )
        for rank, worker in enumerate(processes):
            try:
                code = worker.wait(timeout=40)
            except subprocess.TimeoutExpired:
                error = f"rank {rank} timed out"
                break
            if code != 0:
                error = f"rank {rank} exited with status {code}"
                break
    finally:
        for worker in processes:
            if worker.poll() is None:
                worker.kill()
            worker.wait()

    if error:
        output = "\n".join(
            f"rank {rank}:\n{path.read_text(encoding='utf-8', errors='replace')}"
            for rank, path in enumerate(logs) if path.exists()
        )
        pytest.fail(f"{error}\n{output}")
