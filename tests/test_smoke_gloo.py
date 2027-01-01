"""Exercise a real two-rank CPU collective without model downloads."""
import os
import subprocess
import sys

import pytest
import torch.distributed as dist


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable"
)
def test_two_rank_gloo(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(
        "import sys\n"
        "import torch\n"
        "import torch.distributed as d\n"
        "d.init_process_group('gloo', init_method=sys.argv[1], "
        "rank=int(sys.argv[2]), world_size=2)\n"
        "x = torch.tensor([int(sys.argv[2]) + 1])\n"
        "d.all_reduce(x)\n"
        "assert x.item() == 3\n"
        "d.destroy_process_group()\n", encoding="utf-8"
    )
    rendezvous = (tmp_path / "rendezvous").resolve().as_uri()
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    workers = [subprocess.Popen([sys.executable, str(script), rendezvous, str(rank)], env=env)
               for rank in range(2)]
    try:
        for worker in workers:
            assert worker.wait(timeout=40) == 0
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
