# Contributing

1. Create a virtual environment with uv venv --python 3.12 && uv pip install -e ".[dev]".
2. Verify all quality gates before opening a PR:
   - uv run ruff check src tests benchmarks
   - uv run ruff format --check src tests benchmarks
   - uv run bandit -r src/ -ll
   - uv run pytest -v
3. Keep public modules documented and avoid introducing unverified benchmark numbers.
