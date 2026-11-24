# Default recipe to list all available commands
default:
    @just --list

# Run the 40x40 ground-truth smoke sweep with plots (needs the local src/bernd)
smoke:
    PYTHONPATH=src python -m bernd.sweep src/bernd/configs/smoke_40x40.toml

# Run all quality gates (Lint, Format, Types, Tests)
check-all: lint format-check type-check test

# Run the pytest suite with code coverage tracking
test:
    pytest

# Run ruff linter and automatically fix safe code violations
lint:
    ruff check . --fix

# Check formatting rules without changing files
format-check:
    ruff format --check .

# Automatically format all source files using ruff
format:
    ruff format .

# Run static type checking on the bcs_pinn package
type-check:
    mypy src/bcs_pinn

# Install the project in editable mode with dev tools
install:
    pip install -e .[dev]

# Create the conda environment from environment.yml
env:
    conda env create -f environment.yml

# Clean up temporary cache directories and build artifacts
clean:
    rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build src/*.egg-info coverage.xml
