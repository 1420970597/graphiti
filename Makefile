.PHONY: install format lint test all check

# Define variables
PYTHON = python3
UV = uv
PYTEST = $(UV) run pytest
RUFF = $(UV) run ruff
PYRIGHT = $(UV) run pyright
SERVER_PYTHON ?= /opt/server-venv/bin/python
SERVER_PYTHONPATH = $(CURDIR):$(CURDIR)/server

# Default target
all: format lint test

# Install dependencies
install:
	$(UV) sync --extra dev

# Format code
format:
	$(RUFF) check --select I --fix
	$(RUFF) format

# Lint code
lint:
	$(RUFF) check
	$(PYRIGHT)

# Run tests
test:
	DISABLE_FALKORDB=1 DISABLE_NEPTUNE=1 $(PYTEST) tests/ -m "not integration" --ignore=tests/business_core/test_datasets.py
	cd server && DISABLE_FALKORDB=1 DISABLE_NEPTUNE=1 PYTHONPATH=$(SERVER_PYTHONPATH) $(SERVER_PYTHON) -m pytest tests -m "not integration"
	DISABLE_FALKORDB=1 DISABLE_NEPTUNE=1 PYTHONPATH=$(SERVER_PYTHONPATH) $(SERVER_PYTHON) -m pytest tests/business_core/test_datasets.py -m "not integration"

# Run format, lint, and test
check: format lint test
