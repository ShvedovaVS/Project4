init:
	uv sync
	uv run pre-commit install

sync:
	uv sync --all-groups

lint:
	uv run ruff check src tests
	uv run black --check src tests

format:
	uv run ruff check --select I --fix .
	uv run ruff format .

typecheck:
	uv run mypy src/

test:
	uv run pytest -q

bot:
	uv run python -m src.bot

train:
	uv run python -m src.train