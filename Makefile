.PHONY: help install install-ai format lint test build docker clean

help: ## Show this list
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "%-12s %s\n", $$1, $$2}'

install: ## Install for development
	python -m pip install -e ".[dev]"

install-ai: ## Install for development, with the AI engine
	python -m pip install -e ".[dev,ai]"

format: ## Format the code and fix what can be fixed
	ruff check --fix .
	black .

lint: ## Check style, as CI does
	ruff check .
	black --check .

test: ## Run the tests
	pytest

build: ## Build the package
	python -m build

docker: ## Build the Docker image
	docker build -f docker/Dockerfile -t bodhi-unwatermark .

clean: ## Delete build output and caches
	rm -rf build dist .pytest_cache .ruff_cache .coverage htmlcov
