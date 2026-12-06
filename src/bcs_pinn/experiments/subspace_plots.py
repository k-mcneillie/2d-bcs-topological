"""Plots for subspace transfer, refinement, and low-energy observables."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from bcs_pinn.experiments.reporting import Scalar, plt, save_figure


def plot_benchmark(
    rows: Sequence[dict[str, Scalar]],
    strengths: np.ndarray,
    sweep: np.ndarray,
    out: Path,
) -> None:
    """Summarise held-out subspace accuracy and fixed-budget refinement."""
    names = list(dict.fromkeys(str(row["case"]) for row in rows))
    fig, axes = plt.subplots(
        2, len(names), figsize=(3.4 * len(names), 6), layout="constrained"
    )
    methods = list(dict.fromkeys(str(row["method"]) for row in rows))
    for column, name in enumerate(names):
        for method in methods:
            selected = [
                row for row in rows if row["case"] == name and row["method"] == method
            ]
            steps = [int(row["step"]) for row in selected]
            axes[0, column].plot(
                steps, [float(row["overlap"]) for row in selected], ".-", label=method
            )
            axes[1, column].semilogy(
                steps, [float(row["max_ritz_residual"]) for row in selected], ".-"
            )
        axes[0, column].set(title=name.replace("_", " "), ylim=(-0.03, 1.03))
        axes[1, column].set(xlabel="Inverse-filter steps")
    axes[0, 0].set(ylabel="Reference projector overlap")
    axes[1, 0].set(ylabel="Max Ritz residual (t)")
    axes[0, 0].legend()
    save_figure(fig, out / "refinement.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(strengths, sweep[:, 0, :], color="black", linewidth=1)
    axes[0].plot(strengths, sweep[:, 1, :], "--", color="tab:orange", linewidth=1)
    axes[0].plot([], [], color="black", label="Reference")
    axes[0].plot([], [], "--", color="tab:orange", label="Learned Ritz")
    axes[0].legend()
    axes[0].set(xlabel="Magnetic strength $V_m/t$", ylabel="Subgap energy $E/t$")
    actual, predicted = sweep[:, 0, :].ravel(), sweep[:, 1, :].ravel()
    bounds = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    axes[1].plot(bounds, bounds, color="0.6", linewidth=1)
    axes[1].scatter(actual, predicted, color="tab:orange", s=14)
    axes[1].set(xlabel="Reference $E/t$", ylabel="Learned Ritz $E/t$")
    save_figure(fig, out / "pole_accuracy.png")


def plot_spectrum(example: dict[str, np.ndarray], out: Path) -> None:
    """Compare the four-mode electron LDOS at the chain and across the lattice."""
    ny, nx = example["shape"]
    sites = example["sites"]
    omegas = np.linspace(-0.15, 0.15, 301)
    eta = 0.004
    profiles, maps = [], []
    for model in ("exact", "learned"):
        energies = example[f"{model}_energies"]
        states = example[f"{model}_vectors"].reshape(ny * nx, 4, -1)
        weights = (abs(states[:, :2]) ** 2).sum(axis=1)
        lorentzian = (eta / np.pi) / ((omegas[:, None] - energies) ** 2 + eta**2)
        profiles.append(lorentzian @ weights[sites].T)
        maps.append((weights @ lorentzian[len(omegas) // 2]).reshape(ny, nx))
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for idx, label in enumerate(("Chain end", "Chain centre")):
        site = 0 if idx == 0 else len(sites) // 2
        axes[0, idx].plot(omegas, profiles[0][:, site], label="Reference")
        axes[0, idx].plot(omegas, profiles[1][:, site], "--", label="Learned Ritz")
        axes[0, idx].set(
            title=label, xlabel=r"$\omega/t$", ylabel="Four-mode LDOS (1/t)"
        )
        axes[0, idx].legend()
    vmax = max(image.max() for image in maps)
    for axis, image, label in zip(
        axes[1], maps, ("Reference", "Learned Ritz"), strict=True
    ):
        mesh = axis.imshow(image, origin="lower", vmin=0, vmax=vmax, cmap="magma")
        axis.set(title=f"{label}, zero-energy LDOS, η = {eta}t", xlabel="x", ylabel="y")
    fig.colorbar(mesh, ax=list(axes[1]), label="Four-mode LDOS (1/t)")
    save_figure(fig, out / "ldos.png")
