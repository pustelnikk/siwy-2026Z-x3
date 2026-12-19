"""Command-line interface: ``audiosanity --help``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

# define a CLI app
app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # only warning/error for specified external apps
    for noisy in ("httpx", "httpx2", "huggingface_hub", "urllib3", "fsspec"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@app.command()
def download(
    dataset: Annotated[str, typer.Argument(help="Dataset to fetch: esc50 | sonics.")] = "esc50",
    raw_dir: Path = Path("data/raw"),
    split: Annotated[str, typer.Option(help="SONICS split to sample from (train | valid | test).")] = "test",
    n_per_class: Annotated[int, typer.Option(help="SONICS: real and fake songs to fetch (each).")] = 150,
    seed: int = 0,
) -> None:
    """Download a dataset into data/raw (never modified afterwards; SONICS samples can be extended)."""
    if dataset == "esc50":
        from audiosanity.data import download_esc50

        typer.echo(download_esc50(raw_dir))
    elif dataset == "sonics":
        from audiosanity.sonics import download_sonics

        typer.echo(download_sonics(raw_dir, split, n_per_class, seed))
    else:
        raise typer.BadParameter(f"unknown dataset {dataset!r}")


@app.command()
def run(
    config: Annotated[Path, typer.Argument(exists=True, help="YAML config, e.g. configs/pilot.yaml")],
    overrides: Annotated[list[str] | None, typer.Argument(help="Overrides like data.n_clips=10")] = None,
) -> None:
    """Run the battery described by CONFIG and write a results directory."""
    from audiosanity.config import load_config
    from audiosanity.pipeline import run_experiment

    run_dir = run_experiment(load_config(config, overrides))
    typer.echo(f"Results written to {run_dir}")


@app.command("train-head")
def train_head(
    config: Annotated[Path, typer.Argument(exists=True, help="e.g. configs/ast_esc50_head.yaml")],
    overrides: Annotated[list[str] | None, typer.Argument(help="Overrides like optim.epochs=50")] = None,
) -> None:
    """Train a task-specific head on a frozen backbone and save a loadable checkpoint."""
    import json

    from audiosanity.config import TrainHeadConfig, load_config
    from audiosanity.heads import train_head as run_training

    out_dir = run_training(load_config(config, overrides, schema=TrainHeadConfig))
    accuracy = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))["accuracy"]
    typer.echo(f"Checkpoint written to {out_dir}  accuracy: {accuracy}")


@app.command()
def plot(
    run_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    overrides: Annotated[list[str] | None, typer.Argument(help="e.g. plot.measure=ssim")] = None,
) -> None:
    """Re-draw the figures of an existing run from its summary.csv and config.yaml."""
    from audiosanity.config import load_config
    from audiosanity.plotting import plot_all

    cfg = load_config(run_dir / "config.yaml", overrides)
    summary = pd.read_csv(run_dir / "summary.csv")
    for path in plot_all(summary, run_dir / "figures", cfg.plot.normalization, cfg.plot.measure):
        typer.echo(path)


@app.command()
def verdicts(
    run_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    overrides: Annotated[list[str] | None, typer.Argument(help="e.g. verdict.margin=0.1")] = None,
) -> None:
    """Recompute pass/fail verdicts of an existing run from its results.csv and config.yaml."""
    from audiosanity.config import load_config
    from audiosanity.verdicts import write_verdicts

    cfg = load_config(run_dir / "config.yaml", overrides)
    write_verdicts(pd.read_csv(run_dir / "results.csv"), run_dir, cfg)
    typer.echo((run_dir / "verdicts.md").read_text(encoding="utf-8"))


@app.command()
def methods() -> None:
    """List available models, attribution methods, checks and measures."""
    from audiosanity.attribution import METHODS
    from audiosanity.checks import CHECKS
    from audiosanity.measures import MEASURES
    from audiosanity.models import REGISTRY

    typer.echo(f"models:   {', '.join(REGISTRY)}")
    typer.echo(f"methods:  {', '.join(METHODS)}")
    typer.echo(f"checks:   {', '.join(CHECKS)}")
    typer.echo(f"measures: {', '.join(MEASURES)}")


if __name__ == "__main__":
    app()
