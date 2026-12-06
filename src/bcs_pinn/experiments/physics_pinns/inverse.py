"""Infer exchange strengths from sparse spectra with a physics-only decoder."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from matplotlib import pyplot as plt
from scipy.optimize import least_squares
from torch import Tensor, nn

from bcs_pinn.experiments.physics_pinns.spectrometer import LOWER, UPPER, Spectrometer
from bcs_pinn.experiments.physics_pinns.training import fit
from bcs_pinn.experiments.reporting import Scalar, save_figure, write_table

PROTOCOLS = ("left_only", "both")
MASK = np.asarray([[True, False], [True, True]])
NOISE = 0.025


def _observations(spectra: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.maximum(spectra * (1 + rng.normal(0, NOISE, spectra.shape)), 0.0)


def _predict(model: nn.Module, measured: Tensor) -> Tensor:
    available = torch.from_numpy(MASK)
    log_spectrum = torch.log1p(measured[None] * available[..., None])
    features = torch.cat((log_spectrum.flatten(1), available), dim=1)
    raw: Tensor = model(features.float())
    return LOWER + (UPPER - LOWER) * raw.sigmoid().double()


def _fit_numerically(
    apparatus: Spectrometer, observed: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, float]:
    target = np.log1p(observed[mask])

    def residual(strengths: np.ndarray) -> np.ndarray:
        predicted = apparatus.numpy_spectra(strengths)[:2][mask]
        return np.asarray((np.log1p(predicted) - target).ravel(), dtype=np.float64)

    starts = np.asarray(
        [(0.62, 0.62), (0.62, 1.48), (1.48, 0.62), (1.48, 1.48), (1.05, 1.05)]
    )
    solutions = [
        least_squares(residual, start, bounds=(LOWER, UPPER), max_nfev=100)
        for start in starts
    ]
    results = [result for result in solutions if result.success]
    if not results:
        raise RuntimeError("All bounded spectroscopy inversions failed to converge")
    best = min(results, key=lambda result: result.cost)
    return np.asarray(best.x), float(np.linalg.svd(best.jac, compute_uv=False)[-1])


def _cases(rng: np.random.Generator, count: int) -> np.ndarray:
    values = rng.uniform(LOWER, UPPER, (count, 2))
    # Reserve the weak-left/strong-right corner for evaluation.
    held = (values[:, 0] < 0.78) & (values[:, 1] > 1.32)
    while held.any():
        values[held] = rng.uniform(LOWER, UPPER, (int(held.sum()), 2))
        held = (values[:, 0] < 0.78) & (values[:, 1] > 1.32)
    return values


def run(args: Namespace, rng: np.random.Generator) -> None:
    """Train using only reconstruction of available spectra via the BdG model."""
    apparatus = Spectrometer()
    training = [
        torch.from_numpy(_observations(spec, rng))
        for spec in apparatus.numpy_spectra(_cases(rng, args.train_cases))[:, :2]
    ]
    validation = [
        torch.from_numpy(_observations(spec, rng))
        for spec in apparatus.numpy_spectra(_cases(rng, args.val_cases))[:, :2]
    ]
    n_energy = len(apparatus.energies)
    model = nn.Sequential(
        nn.Linear(2 * n_energy + 2, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 2),
    )
    mask = torch.from_numpy(MASK)
    weights = mask / mask.sum(dim=-1, keepdim=True)

    def loss(measured: Tensor) -> Tensor:
        strengths = _predict(model, measured)
        estimate = apparatus.predict(strengths)[:, :2]
        difference = torch.log1p(estimate) - torch.log1p(measured)
        return (difference.square().mean(dim=-1) * weights).sum(dim=-1).mean()

    fit(
        model,
        lambda i: loss(training[i]),
        lambda i: loss(validation[i]),
        (len(training), len(validation)),
        epochs=args.epochs,
        seed=args.seed,
        out=args.out / "reconstruction",
        loss_label="Observed log-LDOS reconstruction MSE",
    )
    _evaluate(model, apparatus, np.random.default_rng(4507), args.out)


@torch.no_grad()
def _evaluate(
    model: nn.Module, apparatus: Spectrometer, rng: np.random.Generator, out: Path
) -> None:
    rows: list[dict[str, Scalar]] = []
    example: dict[str, np.ndarray] = {}
    held = np.column_stack((rng.uniform(0.48, 0.76, 6), rng.uniform(1.35, 1.62, 6)))
    for i, target in enumerate(np.vstack((_cases(rng, 12), held))):
        group = "interpolation" if i < 12 else "held_out_corner"
        exact = apparatus.exact_spectra(target)
        np.testing.assert_allclose(apparatus.numpy_spectra(target), exact, atol=2e-12)
        observed = _observations(exact[:2], rng)
        predictions = _predict(model, torch.from_numpy(observed)).numpy()
        for j, protocol in enumerate(PROTOCOLS):
            available = MASK[j]
            reference, sensitivity = _fit_numerically(apparatus, observed, available)
            for name, strengths in (
                ("Inverse PINN", predictions[j]),
                ("Multistart fit", reference),
            ):
                spectra = apparatus.numpy_spectra(strengths)
                observed_error = np.log1p(spectra[:2][available]) - np.log1p(
                    observed[available]
                )
                blind_error = spectra[2] - exact[2]
                rows.append(
                    {
                        "case": i,
                        "group": group,
                        "probe_protocol": protocol,
                        "method": name,
                        "left_true": float(target[0]),
                        "right_true": float(target[1]),
                        "left_pred": float(strengths[0]),
                        "right_pred": float(strengths[1]),
                        "strength_mae": float(np.abs(strengths - target).mean()),
                        "observed_log_ldos_rmse": float(
                            np.sqrt(np.mean(observed_error**2))
                        ),
                        "blind_ldos_rmse": float(np.sqrt(np.mean(blind_error**2))),
                        "smallest_fit_sensitivity": sensitivity,
                    }
                )
                if i == 12:
                    example[f"{name} ({protocol})"] = spectra
        logger.info("Inverse spectroscopy | case {} | {}", i, group)
        if i == 12:
            example["Exact"] = exact
            example["Observed"] = observed
    write_table(out / "benchmark.csv", rows)
    _plot(rows, example, apparatus.energies, out)


def _plot(
    rows: list[dict[str, Scalar]],
    example: dict[str, np.ndarray],
    energies: np.ndarray,
    out: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for j, protocol in enumerate(PROTOCOLS):
        for k, side in enumerate(("left", "right")):
            ax = axes[j, k]
            ax.plot([LOWER, UPPER], [LOWER, UPPER], "k--", linewidth=1)
            for method in ("Inverse PINN", "Multistart fit"):
                for group, marker in (("interpolation", "o"), ("held_out_corner", "^")):
                    data = [
                        row
                        for row in rows
                        if row["method"] == method
                        and row["probe_protocol"] == protocol
                        and row["group"] == group
                    ]
                    ax.scatter(
                        [row[f"{side}_true"] for row in data],
                        [row[f"{side}_pred"] for row in data],
                        label=f"{method}, {group.replace('_', ' ')}",
                        marker=marker,
                        s=22,
                    )
            ax.set(
                xlabel=f"True {side} strength (t)",
                ylabel=f"Inferred {side} strength (t)",
                title=protocol.replace("_", " "),
            )
    axes[0, 0].legend(fontsize=7)
    save_figure(fig, out / "strength_recovery.png")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for j, (axis, name) in enumerate(
        zip(axes, ("Left probe", "Right probe", "Blind probe"), strict=True)
    ):
        axis.plot(energies, example["Exact"][j], "k", linewidth=2, label="Exact")
        if j < 2:
            axis.scatter(
                energies, example["Observed"][j], s=9, color="gray", label="Noisy input"
            )
        for method, spectrum in example.items():
            if method.startswith(("Inverse", "Multistart")):
                axis.plot(energies, spectrum[j], "--", label=method.replace("_", " "))
        axis.set(xlabel="Energy (t)", ylabel="Electron LDOS (1/t)", title=name)
    axes[0].legend(fontsize=7)
    save_figure(fig, out / "held_out_spectra.png")
