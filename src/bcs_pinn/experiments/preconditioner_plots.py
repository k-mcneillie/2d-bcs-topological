"""Plots for Green-function accuracy, convergence and end-to-end cost."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.ticker import NullFormatter

from bcs_pinn.experiments.reporting import Scalar, plt, save_figure


def plot_benchmark(
    rows: Sequence[dict[str, Scalar]],
    traces: Sequence[dict[str, Scalar]],
    out: Path,
) -> None:
    """Plot convergence at small eta and elapsed time at all test broadenings."""
    cases = list(dict.fromkeys(str(row["case"]) for row in rows))
    methods = list(dict.fromkeys(str(row["method"]) for row in rows))
    etas = sorted({float(row["eta"]) for row in rows})
    colours = dict(zip(methods, ("0.25", "C0", "C1", "C2", "C3"), strict=True))
    fig, axes = plt.subplots(
        2, len(cases), figsize=(4.2 * len(cases), 6.8), layout="constrained"
    )
    for index, case in enumerate(cases):
        for method in methods:
            selected = [
                row
                for row in traces
                if row["case"] == case
                and row["method"] == method
                and row["eta"] == 0.003
            ]
            if selected:
                axes[0, index].semilogy(
                    [int(row["iteration"]) for row in selected],
                    [float(row["relative_residual"]) for row in selected],
                    color=colours[method],
                )
            timings = sorted(
                (
                    row
                    for row in rows
                    if row["case"] == case and row["method"] == method
                ),
                key=lambda row: float(row["eta"]),
            )
            axes[1, index].loglog(
                [float(row["eta"]) for row in timings],
                [float(row["total_seconds"]) for row in timings],
                "o-",
                color=colours[method],
                label=method,
            )
            for row in timings:
                if row["info"] or float(row["fallback_seconds"]) > 0:
                    axes[1, index].scatter(
                        row["eta"],
                        row["total_seconds"],
                        marker="x",
                        color=colours[method],
                        zorder=3,
                        s=85,
                    )
        axes[0, index].axhline(1e-8, color="0.6", linestyle=":")
        axes[0, index].set(
            title=f"{case.replace('_', ' ')} at η = 0.003t", xlabel="GMRES iteration"
        )
        axes[1, index].set(xlabel=r"Broadening $\eta/t$")
        axes[1, index].set_xticks(etas, [f"{eta:g}" for eta in etas])
        axes[1, index].xaxis.set_minor_formatter(NullFormatter())
    axes[0, 0].set(ylabel="Relative residual")
    axes[1, 0].set(ylabel="Single-query time (s)")
    axes[1, -1].legend(title="× hit limit or fell back", fontsize=8)
    save_figure(fig, out / "convergence_and_timing.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained")
    iterative = ("GMRES", "Clean GMRES", "Learned GMRES")
    for index, method in enumerate(iterative):
        points = [row for row in rows if row["method"] == method]
        axes[0].scatter(
            np.full(len(points), index),
            [float(row["raw_relative_error"]) for row in points],
            color=colours[method],
        )
        axes[1].scatter(
            [int(row["iterations"]) for row in points],
            [float(row["solve_seconds"]) for row in points],
            color=colours[method],
            label=method,
        )
    axes[0].set_xticks(range(len(iterative)), iterative, rotation=12)
    axes[0].set(yscale="log", ylabel="Raw relative error vs sparse LU")
    axes[1].set(yscale="log", xlabel="GMRES iterations", ylabel="Solve time (s)")
    axes[1].legend()
    save_figure(fig, out / "solver_errors.png")


def plot_ldos(
    energies: np.ndarray,
    exact: np.ndarray,
    learned: np.ndarray,
    raw: np.ndarray,
    fallbacks: np.ndarray,
    path: Path,
) -> None:
    """Show raw spectral accuracy and where LU replaced any source solve."""
    ldos = -exact.sum(axis=1).imag / np.pi
    predicted = -learned.sum(axis=1).imag / np.pi
    raw_ldos = -raw.sum(axis=1).imag / np.pi
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    axes[0].plot(energies, ldos, color="black", label="Sparse LU reference")
    axes[0].plot(energies, raw_ldos, "--", color="C2", label="Raw learned GMRES")
    mask = fallbacks > 0
    axes[0].scatter(
        energies[mask], ldos[mask], marker="x", color="C3", label="LU fallback"
    )
    accepted = exact.size - int(fallbacks.sum())
    axes[0].set(
        title=f"GMRES accepted {accepted}/{exact.size} source solves",
        xlabel=r"$\omega/t$",
        ylabel="Electron LDOS (1/t)",
    )
    axes[0].legend(fontsize=8)
    axes[1].scatter(exact.real.ravel(), raw.real.ravel(), label="Real", s=14)
    axes[1].scatter(exact.imag.ravel(), raw.imag.ravel(), label="Imaginary", s=14)
    limits = [
        min(exact.real.min(), exact.imag.min(), raw.real.min(), raw.imag.min()),
        max(exact.real.max(), exact.imag.max(), raw.real.max(), raw.imag.max()),
    ]
    axes[1].plot(limits, limits, color="0.6", linewidth=1)
    axes[1].set(xlabel="Reference diagonal G", ylabel="Raw learned diagonal G")
    axes[1].legend(fontsize=8)
    for result, label in (
        (predicted, "With LU fallback"),
        (raw_ldos, "Before fallback"),
    ):
        axes[2].semilogy(
            energies, np.maximum(abs(result - ldos), 1e-16), ".-", label=label
        )
    axes[2].set(xlabel=r"$\omega/t$", ylabel="Absolute LDOS error (1/t)")
    axes[2].legend(fontsize=8)
    save_figure(fig, path)


def plot_action_map(out: Path) -> None:
    """Show the raw Nambu Green column next to the reference and their error."""
    with np.load(out / "held_out_ring_eta_0.003.npz") as sample:
        reference = sample["reference"]
        raw = sample["raw"]
        ny, nx, _ = reference.shape
        source = int(sample["source"]) // 4
    panels = [
        np.linalg.norm(reference, axis=2),
        np.linalg.norm(raw, axis=2),
        np.linalg.norm(raw - reference, axis=2),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    vmax = max(panels[0].max(), panels[1].max())
    for index, (axis, field, title) in enumerate(
        zip(
            axes,
            panels,
            ("Sparse LU", "Raw learned solve", "Absolute error"),
            strict=True,
        )
    ):
        image = axis.imshow(
            field, origin="lower", vmin=0, vmax=vmax if index < 2 else None
        )
        axis.scatter(
            source % nx, source // nx, s=30, facecolors="none", edgecolors="white"
        )
        axis.set(
            title=title,
            xlabel="x",
            ylabel="y",
            xlim=(-0.5, nx - 0.5),
            ylim=(-0.5, ny - 0.5),
        )
        fig.colorbar(image, ax=axis, label="Nambu block norm (1/t)")
    save_figure(fig, out / "green_action_map.png")
