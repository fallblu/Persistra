.PHONY: check

check:
	uv sync --locked --group dev
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .
	uv run --no-sync pyright
	uv run --no-sync pytest
