.PHONY: lint test
lint:
	uv run ruff check .
test:
	uv run pytest -m "not gpu"
