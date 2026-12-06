"""Scientific plots for the held-out chiral-vector comparison."""

from pathlib import Path

import numpy as np

from bcs_pinn.experiments.reporting import Scalar, plt, save_figure


def plot_results(
    rows: list[dict[str, Scalar]], maps: dict[str, np.ndarray], out: Path
) -> None:
    """Plot held-out overlaps, splitting estimates and real-space mode densities."""
    candidates = [r for r in rows if r["method"] != "Reference SVD"]
    cases = list(dict.fromkeys(str(r["case"]) for r in candidates))
    methods = list(dict.fromkeys(str(r["method"]) for r in candidates))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for method in methods:
        groups = [
            [r for r in candidates if r["case"] == case and r["method"] == method]
            for case in cases
        ]
        overlaps = np.array([[float(r["overlap"]) for r in group] for group in groups])
        estimates = [
            np.median([float(r["pair_energy"]) for r in group]) for group in groups
        ]
        exact = [float(group[0]["exact_energy"]) for group in groups]
        x = np.arange(len(cases))
        line = axes[0].plot(x, overlaps.mean(axis=1), "o-", label=method)[0]
        axes[0].fill_between(
            x,
            overlaps.min(axis=1),
            overlaps.max(axis=1),
            color=line.get_color(),
            alpha=0.12,
        )
        axes[1].loglog(exact, estimates, "o", color=line.get_color())
    axes[0].set_xticks(
        np.arange(len(cases)), [n.replace("_", " ") for n in cases], rotation=33
    )
    axes[0].set(ylabel="Mean squared chiral-vector overlap", ylim=(-0.02, 1.03))
    axes[0].legend(fontsize=8, ncol=2)
    limits = axes[1].get_xlim()
    axes[1].loglog(limits, limits, "k:", linewidth=1)
    axes[1].set(
        xlabel="Exact smallest singular value (t)", ylabel="Predicted pair energy (t)"
    )
    for axis in axes:
        axis.grid(alpha=0.2)
    save_figure(fig, out / "held_out_comparison.png")

    shown = (
        "Reference SVD",
        "Full lifted solve",
        "gnn",
        "fno",
        "transformer",
        "endpoint",
    )
    fig, axes = plt.subplots(
        len(shown), 2, figsize=(10, 10), layout="constrained", sharex=True, sharey=True
    )
    densities = [(maps[name] ** 2).sum(axis=-1) for name in shown]
    vmax = max(field.max() for field in densities)
    for i, name in enumerate(shown):
        for sector, axis in enumerate(axes[i]):
            image = axis.imshow(
                densities[i][sector], origin="lower", vmin=0, vmax=vmax, cmap="magma"
            )
            axis.set_ylabel(name)
            if i == 0:
                axis.set_title(f"Chiral sector {'+' if sector == 0 else '−'}")
    fig.colorbar(image, ax=list(axes.flat), label="Site weight")
    save_figure(fig, out / "long_chain_modes.png")
