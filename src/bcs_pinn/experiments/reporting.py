"""Reproducible run setup and shared experiment diagnostics."""

import argparse
import csv
import json
import platform
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import numpy as np
import torch
from loguru import logger

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

type Scalar = str | float | int | bool


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def run_parser(description: str, destination: Path) -> argparse.ArgumentParser:
    """Define the controls shared by both CPU experiment entry points."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, default=destination)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=_positive_int, default=32)
    parser.add_argument("--train-cases", type=_positive_int, default=48)
    parser.add_argument("--val-cases", type=_positive_int, default=12)
    parser.add_argument("--threads", type=_positive_int, default=2)
    return parser


def start_run(args: argparse.Namespace) -> np.random.Generator:
    """Create the output directory and record reproducibility metadata."""
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=False)
    logger.add(out / "run.log", level="INFO", colorize=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    hardware = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": "cpu",
    }
    with (out / "run.json").open("w") as file:
        json.dump({**vars(args), **hardware}, file, indent=2, default=str)
    logger.info("Run {} | seed {} | {}", out, args.seed, hardware)
    return np.random.default_rng(args.seed)


def write_table(path: Path, rows: Sequence[Mapping[str, Scalar]]) -> None:
    """Save a metric table with named columns."""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(figure: Figure, path: Path) -> None:
    """Write a standalone publication-size PNG and release the figure."""
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_training(
    history: Sequence[dict[str, float]],
    out: Path,
    *,
    loss_label: str = "Physics loss",
    signed: bool = False,
) -> None:
    """Plot loss, gradient norms, learning rate and epoch duration."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    epochs = [row["epoch"] for row in history]
    ax = axes[0, 0]
    for split in ("train", "validation"):
        ax.plot(epochs, [row[split] for row in history], label=split.title())
    ax.set(ylabel=loss_label, yscale="linear" if signed else "log")
    ax.legend()
    for axis, field, label in zip(
        axes.flat[1:],
        ("gradient_norm", "learning_rate", "seconds"),
        ("Mean gradient norm", "Learning rate", "Epoch time (s)"),
        strict=True,
    ):
        axis.plot(epochs, [row[field] for row in history])
        axis.set(ylabel=label)
    for axis in axes.flat:
        axis.set(xlabel="Epoch")
        axis.grid(alpha=0.2)
    save_figure(fig, out / "training.png")
