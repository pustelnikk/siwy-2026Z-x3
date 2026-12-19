# Task runner - `just` lists the recipes. Every recipe runs inside the uv environment.

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

default:
    @just --list

# Create / update the virtual environment
setup:
    uv sync

# Download ESC-50 into data/raw
data:
    uv run audiosanity download esc50

# Sample SONICS songs into data/raw/sonics: `just sonics --split train --n-per-class 500`
sonics *args:
    uv run audiosanity download sonics {{args}}

# Run the battery: `just run configs/pilot.yaml data.n_clips=10`
run config="configs/pilot.yaml" *overrides:
    uv run audiosanity run {{config}} {{overrides}}

# Train a task head on a frozen backbone: `just train-head configs/ast_esc50_head.yaml optim.epochs=50`
train-head config="configs/ast_esc50_head.yaml" *overrides:
    uv run audiosanity train-head {{config}} {{overrides}}

# Fast end-to-end run on 4 clips
smoke:
    uv run audiosanity run configs/smoke.yaml

# Re-draw figures of a run: `just plot results/<run> plot.measure=ssim`
plot run_dir *overrides:
    uv run audiosanity plot {{run_dir}} {{overrides}}

# Recompute pass/fail verdicts of a run: `just verdicts results/<run> verdict.margin=0.1`
verdicts run_dir *overrides:
    uv run audiosanity verdicts {{run_dir}} {{overrides}}

# Unit tests (tiny random models, no downloads)
test *args:
    uv run pytest {{args}}

# Lint + format check
lint:
    uv run ruff check .
    uv run ruff format --check .

# Auto-format and fix lint issues
fmt:
    uv run ruff format .
    uv run ruff check --fix .

# Open TensorBoard over all runs
tb:
    uv run tensorboard --logdir results
