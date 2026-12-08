"""Global and gradient-based search over helical magnetic impurity designs."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution, minimize

from bcs_pinn.experiments.inverse_design.scattering import Scattering
from bcs_pinn.experiments.inverse_design.substrate import RealArray

type SpectralLoss = Callable[[RealArray], tuple[float, RealArray]]
type Bounds = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class DesignResult:
    """One candidate that can be independently checked on the full lattice."""

    parameters: RealArray
    loss: float


def helix(parameters: RealArray, length: int) -> tuple[RealArray, RealArray]:
    """Return exchange vectors and their derivatives in strength and pitch."""
    strength, pitch = parameters
    sites = np.arange(length)
    phase = pitch * sites
    x, z = np.cos(phase), np.sin(phase)
    direction = np.column_stack((x, np.zeros(length), z))
    tangent = strength * sites[:, None] * np.column_stack((-z, np.zeros(length), x))
    return strength * direction, np.stack((direction, tangent))


def fit_spectra(
    target: RealArray, mask: NDArray[np.bool_] | None = None
) -> SpectralLoss:
    """Match measured electron LDOS on the selected probes and shifts."""
    measured = np.ones(target.shape, dtype=bool) if mask is None else mask
    if measured.shape != target.shape or not measured.any():
        raise ValueError("the measurement mask must select entries of the target")
    signal = target[measured]
    if not np.isfinite(signal).all():
        raise ValueError("observed LDOS samples must be finite")
    scale = float(max(np.sum(signal**2), 1e-20))

    def loss(ldos: RealArray) -> tuple[float, RealArray]:
        residual = ldos[measured] - signal
        gradient = np.zeros_like(ldos)
        gradient[measured] = 2 * residual / scale
        return float(residual @ residual / scale), gradient

    return loss


def endpoint_loss(
    end_probes: int, zero_index: int, *, ldos_scale: float
) -> SpectralLoss:
    """Reward zero-bias signal at both ends and suppress the remaining samples.

    List both endpoint regions first, with end_probes probes per region. Remaining
    samples include interior probes and nonzero energies in the desired gap.
    """
    if end_probes < 1 or ldos_scale <= 0:
        raise ValueError("endpoint regions and LDOS scale must be positive")

    def loss(ldos: RealArray) -> tuple[float, RealArray]:
        if ldos.shape[0] < 2 * end_probes:
            raise ValueError("provide the requested probes at both endpoints")
        selected = np.zeros_like(ldos, dtype=bool)
        selected[: 2 * end_probes, zero_index] = True
        ends = ldos[selected].reshape(2, end_probes).mean(axis=1)
        unwanted = ldos[~selected] / ldos_scale
        samples = max(1, len(unwanted))
        value = -np.log1p(ends / ldos_scale).mean() + unwanted @ unwanted / samples
        gradient = np.empty_like(ldos)
        gradient[selected] = np.repeat(-0.5 / (ldos_scale + ends), end_probes)
        gradient[selected] /= end_probes
        gradient[~selected] = 2 * unwanted / (samples * ldos_scale)
        return float(value), gradient

    return loss


def search_helix(
    scattering: Scattering,
    loss: SpectralLoss,
    initial: RealArray,
    bounds: Bounds,
    rng: np.random.Generator,
    *,
    generations: int = 8,
) -> tuple[list[DesignResult], int]:
    """Run differential evolution followed by bounded analytic-gradient refinement.

    The numerical control and distinct local refinements are returned in loss
    order so callers can apply independent physical acceptance criteria.
    """
    if generations < 1:
        raise ValueError("differential evolution needs at least one generation")
    widths = np.asarray([upper - lower for lower, upper in bounds])
    if np.any(widths <= 0):
        raise ValueError("search bounds must be strictly increasing")
    evaluations = 0

    def evaluate(
        parameters: RealArray, gradient: bool = False
    ) -> tuple[float, RealArray]:
        nonlocal evaluations
        moments, directions = helix(parameters, scattering.n_sites)
        ldos, jacobian = scattering.ldos(
            moments, directions=directions if gradient else None
        )
        value, response = loss(ldos)
        evaluations += 1
        derivative = (
            np.zeros_like(parameters)
            if jacobian is None
            else np.einsum("pf,pfd->d", response, jacobian)
        )
        return value, derivative

    broad = differential_evolution(
        lambda parameters: evaluate(parameters)[0],
        bounds,
        maxiter=generations,
        popsize=6,
        polish=False,
        seed=rng,
        x0=initial,
        tol=0,
    )
    starts = [np.asarray(broad.x, dtype=np.float64), initial]
    for index in np.argsort(broad.population_energies):
        point = np.asarray(broad.population[index], dtype=np.float64)
        if all(np.linalg.norm((point - start) / widths) > 0.08 for start in starts):
            starts.append(point)
            break
    candidates = [DesignResult(initial, evaluate(initial)[0])]
    candidates.append(DesignResult(starts[0], float(broad.fun)))
    for start in starts:
        local = minimize(
            evaluate,
            start,
            args=(True,),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 55, "ftol": 1e-13, "gtol": 1e-9},
        )
        point = np.asarray(local.x, dtype=np.float64)
        if np.isfinite(local.fun) and not any(
            np.linalg.norm((point - result.parameters) / widths) < 1e-6
            for result in candidates
        ):
            candidates.append(DesignResult(point, float(local.fun)))
    return sorted(candidates, key=lambda result: result.loss), evaluations
