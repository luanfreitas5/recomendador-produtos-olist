.PHONY: install lint format typecheck security quality test check download prepare diagnose train all docs clean

install:
	uv sync --all-groups
	uv run pre-commit install --hook-type pre-commit --hook-type commit-msg

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff check --fix src tests
	uv run ruff format src tests

typecheck:
	uv run basedpyright

security:
	uv run --group quality bandit -c pyproject.toml -r src
	uv export --frozen --all-groups --no-hashes --no-emit-project -o req-audit.txt
	uv run --group quality python scripts/audit_dependencies.py -r req-audit.txt --no-deps --disable-pip

quality:
	uv run --group quality vulture
	uv run --group quality xenon --max-absolute B --max-modules A --max-average A src
	uv run --group quality interrogate src

test:
	uv run pytest --cov --cov-report=term-missing

check: lint typecheck security quality test

download:
	uv run python src/main.py download

prepare:
	uv run python src/main.py prepare

diagnose:
	uv run python src/main.py diagnose

train:
	uv run python src/main.py train

all:
	uv run python src/main.py all

docs:
	uv run --group docs mkdocs serve

clean:
	rm -rf req-audit.txt .pytest_cache .ruff_cache .coverage htmlcov site
