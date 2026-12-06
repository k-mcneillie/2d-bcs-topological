"""Learn a real, self-consistent pairing field by minimizing BdG free energy."""

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from matplotlib import pyplot as plt
from scipy.optimize import minimize
from torch import Tensor

from bcs_pinn.experiments.physics_pinns.field_network import FieldNetwork
from bcs_pinn.experiments.physics_pinns.training import fit
from bcs_pinn.experiments.reporting import Scalar, save_figure, write_table
from bernd.hamiltonian import BdGParams, build_hamiltonian
from bernd.impurities.impurity import Impurity
from bernd.lattice import Lattice


@dataclass(frozen=True)
class PairingCase:
    """A finite, open BdG system with on-site attraction and no applied phase."""

    name: str
    normal: Tensor
    normal_band_energy: Tensor
    features: Tensor
    interaction: float
    temperature: float
    impurities: tuple[Impurity, ...]
    vm: float
    mu: float


def _band_energy(spectrum: Tensor, temperature: float) -> Tensor:
    argument = spectrum / (2 * temperature)
    return -(temperature / 2) * torch.logaddexp(argument, -argument).sum()


def build_case(
    name: str,
    shape: tuple[int, int],
    impurities: tuple[Impurity, ...],
    vm: float,
    mu: float,
    interaction: float,
    temperature: float,
) -> PairingCase:
    """Prepare the fixed normal Hamiltonian and model conditioning maps."""
    ny, nx = shape
    lattice = Lattice(nx, ny, "open")
    params = BdGParams(mu=mu, delta=0.0)
    normal_sparse = build_hamiltonian(lattice, params, impurities, vm)
    if np.max(np.abs(normal_sparse.data.imag), initial=0.0) > 1e-12:
        raise ValueError("The pairing PINN requires magnetic spins in the xz plane")
    normal = torch.from_numpy(normal_sparse.toarray().real)
    band = _band_energy(torch.linalg.eigvalsh(normal), temperature)
    sx, sz = np.zeros((2, ny, nx))
    for impurity in impurities:
        sx[impurity.y, impurity.x] = vm * impurity.spin[0]
        sz[impurity.y, impurity.x] = vm * impurity.spin[2]
    y, x = np.indices(shape)
    boundary = np.minimum.reduce([x, nx - 1 - x, y, ny - 1 - y])
    features = np.stack(
        (
            sx,
            sz,
            np.exp(-boundary),
            np.broadcast_to(mu / 2, shape),
            np.broadcast_to(interaction / 3, shape),
            np.broadcast_to(temperature * 4, shape),
        )
    )
    return PairingCase(
        name,
        normal,
        band,
        torch.tensor(features[None], dtype=torch.float32),
        interaction,
        temperature,
        impurities,
        vm,
        mu,
    )


def hamiltonian(case: PairingCase, delta: Tensor) -> Tensor:
    """Insert a real singlet field using the repository's Nambu convention."""
    base = torch.arange(delta.numel()) * 4
    row = torch.cat((base, base + 1, base + 3, base + 2))
    col = torch.cat((base + 3, base + 2, base, base + 1))
    flat = delta.flatten()
    values = torch.cat((flat, -flat, flat, -flat))
    return case.normal.index_put((row, col), values, accumulate=True)


def free_energy(case: PairingCase, delta: Tensor) -> Tensor:
    """Return the mean-field grand potential relative to the normal state.

    The Nambu spectrum counts both signs of each energy. The thermal trace
    carries a factor of one half to undo that doubling. Stationarity gives
    the finite-temperature gap equation.
    """
    spectrum = torch.linalg.eigvalsh(hamiltonian(case, delta))
    pair_energy = delta.square().sum() / case.interaction
    return (
        pair_energy + _band_energy(spectrum, case.temperature) - case.normal_band_energy
    )


def gap_residual(case: PairingCase, delta: Tensor) -> tuple[Tensor, Tensor]:
    """Measure the gap-equation residual using the thermal BdG density matrix."""
    spectrum, vectors = torch.linalg.eigh(hamiltonian(case, delta))
    thermal = vectors * (spectrum / (2 * case.temperature)).tanh()
    base = torch.arange(delta.numel()) * 4
    pair_up = (thermal[base] * vectors[base + 3]).sum(dim=1)
    pair_down = (thermal[base + 1] * vectors[base + 2]).sum(dim=1)
    updated = ((case.interaction / 4) * (pair_up - pair_down)).reshape(delta.shape)
    return delta - updated, spectrum


def _prediction(model: FieldNetwork, case: PairingCase) -> Tensor:
    raw: Tensor = model(case.features)
    raw = raw[0, 0].double()
    return (case.interaction / 2) * (raw + 0.45).tanh()


def _sample(
    rng: np.random.Generator, count: int, split: str, *, broaden: bool
) -> list[PairingCase]:
    cases = []
    for i in range(count):
        ny, nx = ((5, 7), (6, 7), (7, 7))[i % 3] if broaden else (5, 7)
        x, y = nx // 2, ny // 2
        dimer = i % 3 == 2 if not broaden else i % 3 == (i // 3) % 3
        separation = 1 + int(broaden and i % 5 == 0)
        positions = [(x, y), (x + separation, y)] if dimer else [(x, y)]
        if i % 8 == 0:
            positions = []
        temperature_range = (0.28, 0.60) if broaden and i % 4 == 0 else (0.12, 0.29)
        impurities = tuple(
            Impurity(x, y, theta=float(rng.uniform(-1.4, 1.4))) for x, y in positions
        )
        cases.append(
            build_case(
                f"{split}_{i}",
                (ny, nx),
                impurities,
                float(rng.uniform(0.2, 2.1)),
                float(rng.uniform(-1.8, -1.0)),
                float(rng.uniform(2.6, 3.7)),
                float(rng.uniform(*temperature_range)),
            )
        )
    return cases


def _benchmark_cases() -> list[PairingCase]:
    center, right = Impurity(3, 2), Impurity(4, 2, theta=1.4)
    return [
        build_case("clean", (5, 7), (), 0.0, -1.45, 3.2, 0.16),
        build_case("single_weak", (5, 7), (center,), 0.60, -1.45, 3.2, 0.16),
        build_case("single_strong", (5, 7), (center,), 2.2, -1.45, 3.2, 0.16),
        build_case("adjacent_dimer", (5, 7), (center, right), 1.7, -1.35, 3.3, 0.16),
        build_case(
            "separated_dimer", (5, 7), (Impurity(2, 2), right), 1.8, -1.4, 3.25, 0.20
        ),
        build_case("warm_dimer", (5, 7), (center, right), 1.5, -1.3, 2.9, 0.38),
        build_case("hot_clean", (5, 7), (), 0.0, -1.4, 2.7, 0.55),
        build_case(
            "larger_dimer",
            (7, 9),
            (Impurity(4, 3), Impurity(5, 3, theta=1.4)),
            1.7,
            -1.35,
            3.3,
            0.16,
        ),
    ]


def _reference(case: PairingCase) -> Tensor:
    shape = case.features.shape[-2:]
    uniform = np.full(shape, case.interaction / 4)
    reversed_sites = uniform.copy()
    for imp in case.impurities:
        reversed_sites[imp.y, imp.x] *= -1
    starts = (uniform, reversed_sites, uniform / 7)
    solutions = [(0.0, torch.zeros(shape, dtype=torch.float64))]

    def value_and_gradient(flat: np.ndarray) -> tuple[float, np.ndarray]:
        field = torch.from_numpy(flat.reshape(shape))
        residual, spectrum = gap_residual(case, field)
        energy = (
            field.square().sum() / case.interaction
            + _band_energy(spectrum, case.temperature)
            - case.normal_band_energy
        )
        gradient = (2 / case.interaction) * residual
        return energy.item(), gradient.numpy().ravel()

    for start in starts:
        result = minimize(
            value_and_gradient,
            start.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 350},
        )
        if np.max(np.abs(result.jac)) > 1e-6:
            raise RuntimeError(
                f"Pairing reference failed for {case.name}: {result.message}"
            )
        field = torch.from_numpy(result.x.reshape(shape))
        solutions.append((float(result.fun), field * (1 if field.sum() >= 0 else -1)))
    return min(solutions, key=lambda pair: pair[0])[1]


def _plot(
    rows: list[dict[str, Scalar]], maps: dict[str, np.ndarray], out: Path
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for method in dict.fromkeys(row["method"] for row in rows):
        data = [row for row in rows if row["method"] == method]
        names = [str(row["case"]) for row in data]
        for ax, key in zip(
            axes, ("min_gap", "gap_rms", "grand_potential"), strict=True
        ):
            ax.plot(names, [row[key] for row in data], "o-", label=str(method))
    for ax, label in zip(
        axes,
        ("Lowest energy (t)", "Gap equation RMS (t)", "Condensation energy (t)"),
        strict=True,
    ):
        ax.set(ylabel=label)
        ax.tick_params(axis="x", labelrotation=65, labelsize=8)
    axes[0].legend(fontsize=8)
    save_figure(fig, out / "pairing_accuracy.png")
    fig, axes = plt.subplots(1, len(maps), figsize=(12, 3.1), layout="constrained")
    limit = max(float(np.abs(array).max()) for array in maps.values())
    for ax, (name, array) in zip(axes, maps.items(), strict=True):
        im = ax.imshow(array, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(name)
    fig.colorbar(im, ax=axes, label="Pairing field (t)")
    save_figure(fig, out / "strong_dimer_pairing.png")


def run(args: Namespace, rng: np.random.Generator) -> None:
    """Train without pairing labels and evaluate against multistart minimization."""
    train = _sample(rng, args.train_cases, "train", broaden=args.broaden_pairing)
    valid = _sample(rng, args.val_cases, "validation", broaden=args.broaden_pairing)
    model = FieldNetwork(6, 1, width=16)

    def loss(case: PairingCase) -> Tensor:
        delta = _prediction(model, case)
        return free_energy(case, delta) / delta.numel()

    fit(
        model,
        lambda i: loss(train[i]),
        lambda i: loss(valid[i]),
        (len(train), len(valid)),
        epochs=args.epochs,
        seed=args.seed,
        out=args.out / "variational",
        signed=True,
        loss_label="Condensation energy per site (t)",
    )
    _evaluate(model, args.out)


@torch.no_grad()
def _evaluate(model: FieldNetwork, out: Path) -> None:
    rows: list[dict[str, Scalar]] = []
    maps = {}
    for case in _benchmark_cases():
        reference = _reference(case)
        ny, nx = case.features.shape[-2:]
        clean = build_case(
            "clean_baseline",
            (ny, nx),
            (),
            0.0,
            case.mu,
            case.interaction,
            case.temperature,
        )
        exact_clean = _reference(clean)
        fields = {
            "Numerical self-consistent": reference,
            "Frozen clean field": exact_clean,
            "Variational PINN": _prediction(model, case),
        }
        for name, delta in fields.items():
            delta = delta if delta.sum() >= 0 else -delta
            residual, spectrum = gap_residual(case, delta)
            on_impurity = [delta[imp.y, imp.x].item() for imp in case.impurities]
            omega = free_energy(case, delta).item()
            rows.append(
                {
                    "case": case.name,
                    "method": name,
                    "vm": case.vm,
                    "mu": case.mu,
                    "interaction": case.interaction,
                    "temperature": case.temperature,
                    "gap_mae": (delta - reference).abs().mean().item(),
                    "gap_rms": residual.square().mean().sqrt().item(),
                    "grand_potential": omega,
                    "min_gap": spectrum.abs().min().item(),
                    "mean_delta": delta.mean().item(),
                    "impurity_delta": float(np.mean(on_impurity))
                    if on_impurity
                    else "",
                }
            )
            if case.name == "adjacent_dimer":
                maps[name] = delta.numpy()
        logger.info(
            "Pairing | {} | reference mean Δ {:.5f}", case.name, reference.mean().item()
        )
    write_table(out / "benchmark.csv", rows)
    _plot(rows, maps, out)
