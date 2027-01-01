# Tangor

Tangor is a zero-cost AI systems engineering harness. The initial scaffold provides validated YAML run inputs and CPU-safe memory snapshots. GPU benchmarks and their results are not yet implemented.

Install with Python 3.11 or newer using `uv sync`, then run `uv run ruff check .` and `uv run pytest -m "not gpu"`. Optional Hugging Face dependencies are available via `uv sync --extra hf`.
