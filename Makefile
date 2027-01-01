.PHONY: install lint format typecheck security quality test check export download prepare diagnose train all docs clean

install:  ## Instala dependências do projeto
	uv sync --all-groups
	uv run pre-commit install --hook-type pre-commit --hook-type commit-msg

export:  ## Exporta requirements.txt (para quem usa pip)
	uv export --no-hashes --emit-index-url -o requirements.txt

lint:  ## Verifica estilo do código
	uv run ruff check src tests
	uv run ruff format --check src tests

format:  ## Formata código automaticamente
	uv run ruff check --fix src tests
	uv run ruff format src tests

typecheck:  ## Verifica tipos no código
	uv run basedpyright

security:  ## Verifica vulnerabilidades de segurança nas dependências
	uv run --group quality bandit -c pyproject.toml -r src
	uv export --frozen --all-groups --no-hashes --no-emit-project -o req-audit.txt
	uv run --group quality python scripts/audit_dependencies.py -r req-audit.txt --no-deps --disable-pip

quality:  ## Verifica qualidade do código
	uv run --group quality vulture
	uv run --group quality xenon --max-absolute B --max-modules A --max-average A src
	uv run --group quality interrogate src

test:  ## Executa testes unitários e gera relatório de cobertura
	uv run pytest --cov --cov-report=term-missing

check: lint typecheck security quality test  ## Executa todas as verificações de qualidade do código

download:  ## Baixa os dados necessários para o projeto
	uv run python src/main.py download

prepare:  ## Prepara os dados para o projeto
	uv run python src/main.py prepare

diagnose:  ## Executa diagnóstico do projeto
	uv run python src/main.py diagnose

train:  ## Treina o modelo do projeto
	uv run python src/main.py train

all:  ## Executa todas as etapas do projeto (download, prepare, diagnose e train)
	uv run python src/main.py all

docs:  ## Inicia servidor local para documentação do projeto
	uv run --group docs mkdocs serve

clean:  ## Remove arquivos temporários e de cache do projeto
	rm -rf req-audit.txt .pytest_cache .ruff_cache .coverage htmlcov site
