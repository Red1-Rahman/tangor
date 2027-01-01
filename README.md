# Tangor

**Tangor is an early-stage AI systems engineering harness** for studying how large language model (LLM) training and inference behave under limited compute and memory. Its goal is to make systems trade-offs measurable: GPU memory and distributed training, quantization and quality drift, redundant computation in caches, and serving latency under load.

The project is designed around **reproducible experiments, explicit hardware capabilities, and zero-cost development** using local CPU tests and, when available, free Colab or Kaggle GPU runtimes. It is not a pretrained model or a production inference server. The current repository provides the foundations for those experiments; it does **not** yet contain GPU benchmark results or end-to-end LLM training and serving workflows.

## What works today

- **Config-first execution:** Pydantic v2 validates baseline run settings and rejects unknown or invalid fields. YAML is loaded with PyYAML's safe loader.
- **Training primitives:** A PyTorch training step supports gradient accumulation across equal-sized microbatches and optional activation checkpointing. The caller manages model setup, device placement, and distributed process groups.
- **Distributed CPU integration:** A two-rank Gloo test exercises a real `DistributedDataParallel` optimizer step without downloading model weights.
- **Memory observability:** CPU-safe snapshots report PyTorch CUDA allocator counters, including peak allocated and reserved memory when CUDA is available.
- **Checkpoint safety:** Adapter tensor state can be saved atomically and loaded onto CPU with PyTorch's restricted `weights_only` loader. Checkpoint and model weight files are ignored by Git.
- **Quality gates:** CPU tests and Ruff run in GitHub Actions on `ubuntu-latest` and `macos-latest`. The test suite covers validation, training, checkpointing, and distributed integration.
- **Notebook scaffolds:** Unexecuted Colab and Kaggle notebooks detect runtime and CUDA availability and report the missing benchmark prerequisites. They do not run the planned experiments yet.

## Architecture and roadmap

Solid nodes represent implemented foundations. Dashed nodes and connections identify planned systems work; they do not imply measured results or completed integrations. The diagram uses the colorblind-friendly Okabe-Ito palette.

```mermaid
flowchart LR
    subgraph foundation["Implemented: reproducible foundations"]
        config["Validated YAML and run configuration"]:::config
        train["PyTorch training step<br/>gradient accumulation and checkpointing"]:::train
        memory["CPU-safe CUDA memory snapshots"]:::memory
        checkpoint["Tensor-only adapter checkpoints"]:::train
        tests["CPU tests and two-rank Gloo / DDP"]:::tests
        config --> train
        train -->|caller saves state| checkpoint
        tests --> train
    end

    subgraph roadmap["Planned: AI systems experiments"]
        distributed["FSDP / DDP orchestration<br/>and OOM diagnosis"]:::planned
        quant["Quantization and quality drift"]:::planned
        cache["Prefix / KV and semantic caching"]:::planned
        serve["Serving saturation<br/>TTFT / ITL and profiling"]:::planned
        artifacts["Provenance and benchmark artifacts"]:::planned
        distributed -.-> artifacts
        quant -.-> artifacts
        cache -.-> serve
        serve -.-> artifacts
    end

    train -.-> distributed
    memory -.-> distributed

    classDef config fill:#56B4E9,stroke:#000000,color:#000000,stroke-width:2px;
    classDef train fill:#009E73,stroke:#000000,color:#000000,stroke-width:2px;
    classDef memory fill:#E69F00,stroke:#000000,color:#000000,stroke-width:2px;
    classDef tests fill:#F0E442,stroke:#000000,color:#000000,stroke-width:2px;
    classDef planned fill:#FFFFFF,stroke:#0072B2,color:#000000,stroke-width:2px,stroke-dasharray: 5 5;
```

The roadmap focuses on evidence rather than simulated claims: compare distributed memory and activation checkpointing, evaluate precision against model quality, quantify avoided prefill work, and characterize serving throughput and tail latency. These are goals, not results already demonstrated by Tangor.

## Getting started

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync
uv run ruff check .
uv run pytest -m "not gpu"
```

The CPU suite needs no GPU or model-weight downloads. To inspect the validated example configuration and a memory snapshot:

```bash
uv run python -c "from tangor.config import load_config; print(load_config('configs/base.yaml'))"
uv run python -c "from tangor.memory import capture_memory_snapshot; print(capture_memory_snapshot('baseline'))"
```

Optional Hugging Face integrations can be installed with `uv sync --extra hf`; those dependencies do not by themselves implement the planned training or quantization workflows.

## GPU notebooks and hardware limits

- [Distributed training and memory](notebooks/01_kaggle_t4x2_fsdp.ipynb) - the planned FSDP comparison requires two GPUs; a single-T4 Colab runtime cannot run that comparison.
- [Quantization and drift](notebooks/02_colab_quant_drift.ipynb) - intended for a T4 precision and quality study. Native FP8 execution is not supported on T4 and must not be presented as a measured result.
- [Serving and cache benchmark](notebooks/03_serving_cache_bench.ipynb) - intended for cache and serving saturation experiments.

These notebooks are **scaffolds, not benchmark runners**. The corresponding training, quantization, and serving CLI entrypoints and configurations are still being developed. Running a notebook today checks the environment and identifies missing prerequisites; it will not produce the planned benchmark matrix or GPU evidence.

## Repository layout

- `src/tangor/` - validated configuration, memory instrumentation, and training primitives; additional AI systems modules are planned.
- `configs/` - validated run definitions, starting with `base.yaml`.
- `tests/` - deterministic CPU unit and integration tests.
- `notebooks/` - thin, unexecuted runtime scaffolds for future GPU experiments.
- `.github/workflows/` - Ubuntu and macOS CPU checks.

Model weights, raw datasets, and large profiler traces are excluded from the intended versioned artifacts. Future benchmark records are intended to include run provenance, hardware, precision, status, memory, latency, and quality where applicable.
