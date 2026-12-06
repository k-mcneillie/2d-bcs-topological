"""Learn two chiral wavefunctions directly on a 2D BdG lattice."""

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from loguru import logger
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from torch import Tensor
from torch.nn import functional

from bcs_pinn.experiments.chiral_modes.physics import (
    RealArray,
    chiral_block,
    reference_svd,
)
from bcs_pinn.experiments.physics_pinns.field_network import FieldNetwork
from bcs_pinn.experiments.physics_pinns.training import fit
from bcs_pinn.experiments.reporting import Scalar, save_figure, write_table
from bernd.hamiltonian import BdGParams, build_hamiltonian
from bernd.impurities.geometry import line
from bernd.impurities.impurity import Impurity
from bernd.impurities.texture import optimal_pitch
from bernd.lattice import Lattice
from bernd.topology.invariant import band_gap, majorana_number, phase_of
from bernd.topology.ribbon import Ribbon


@dataclass(frozen=True)
class WaveCase:
    """An open lattice with a coplanar chain in the xz spin plane."""

    name: str
    lattice: Lattice
    params: BdGParams
    vm: float
    pitch: float
    impurities: tuple[Impurity, ...]
    features: Tensor
    onsite: Tensor


def build_case(
    name: str,
    shape: tuple[int, int],
    length: int,
    vm: float,
    mu: float,
    ratio: float,
    delta: float = 0.1,
    defect: float = 0.0,
) -> WaveCase:
    """Build model inputs and the exact local staggered chiral blocks."""
    ny, nx = shape
    lattice = Lattice(nx, ny, "open")
    params = BdGParams(mu=mu, delta=delta)
    pitch = ratio * optimal_pitch(params.t, mu)
    impurities = tuple(
        Impurity(x, y, theta=j * pitch + (defect if j == length // 2 else 0))
        for j, (x, y) in enumerate(line(lattice, length))
    )
    sx, sz, mask = np.zeros((3, ny, nx))
    for imp in impurities:
        sx[imp.y, imp.x] = vm * imp.spin[0]
        sz[imp.y, imp.x] = vm * imp.spin[2]
        mask[imp.y, imp.x] = 1
    y, x = np.indices(shape)
    left, right = impurities[0], impurities[-1]
    dl, dr = [np.hypot(x - endpoint.x, y - endpoint.y) for endpoint in (left, right)]
    boundary = np.minimum.reduce([x, nx - 1 - x, y, ny - 1 - y])
    features = np.stack(
        (
            sx,
            sz,
            mask,
            np.exp(-dl / 5),
            np.exp(-dr / 5),
            np.exp(-boundary / 3),
            np.broadcast_to((mu + 3.6) / 0.2, shape),
            np.broadcast_to(delta / 0.1, shape),
        )
    )
    onsite = np.stack((-mu + sz, sx - delta, sx + delta, -mu - sz), axis=-1)
    return WaveCase(
        name,
        lattice,
        params,
        vm,
        pitch,
        impurities,
        torch.tensor(features[None], dtype=torch.float32),
        torch.from_numpy(onsite.reshape(ny, nx, 2, 2)),
    )


def apply(case: WaveCase, field: Tensor, *, transpose: bool = False) -> Tensor:
    """Apply B or B transpose with open edges and staggered nearest hopping."""
    padded = functional.pad(field.permute(2, 0, 1), (1, 1, 1, 1))
    neighbours = (
        padded[:, :-2, 1:-1]
        + padded[:, 2:, 1:-1]
        + padded[:, 1:-1, :-2]
        + padded[:, 1:-1, 2:]
    ).permute(1, 2, 0)
    onsite = case.onsite.mT if transpose else case.onsite
    result: Tensor = (onsite @ field[..., None]).squeeze(
        -1
    ) - case.params.t * neighbours
    return result


def _oscillatory_coordinates(case: WaveCase) -> Tensor:
    y, x = np.indices((case.lattice.ny, case.lattice.nx))
    # The wave number is the Fermi crossing along the axis of the staggered band.
    wave_number = np.arccos(np.clip(-case.params.mu / (2 * case.params.t) - 1, -1, 1))
    channels: list[RealArray] = []
    for endpoint in (case.impurities[0], case.impurities[-1]):
        distance = np.hypot(x - endpoint.x, y - endpoint.y)
        argument = wave_number * distance
        envelope = np.power(1 + distance, -0.5)
        channels.extend((envelope * np.cos(argument), envelope * np.sin(argument)))
    return torch.tensor(np.stack(channels)[None], dtype=torch.float32)


def predictions(
    model: FieldNetwork, case: WaveCase, oscillatory: Tensor | None = None
) -> Tensor:
    """Return independently unit-normalized full-lattice chiral fields."""
    features = (
        case.features
        if oscillatory is None
        else torch.cat((case.features, oscillatory), dim=1)
    )
    raw = model(features)[0].double()
    spatial_shape = raw.shape[1:]
    return (
        functional.normalize(raw.reshape(2, -1), dim=1)
        .reshape(2, 2, *spatial_shape)
        .permute(0, 2, 3, 1)
    )


def objective(case: WaveCase, fields: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return the folded loss, Rayleigh variance, and signed coupling.

    Separately normalized chiral fields need no orthogonality penalty. The
    variance measures whether applying B or its transpose exchanges the
    fields with the same Rayleigh coupling.
    """
    u, v = fields
    btu, bv = apply(case, u, transpose=True), apply(case, v)
    energy = (u * bv).sum()
    folded = (btu.square().sum() + bv.square().sum()) / 2
    variance = (
        (btu - energy * v).square().sum() + (bv - energy * u).square().sum()
    ) / 2
    return folded, variance, energy


def _sample(
    rng: np.random.Generator, count: int, split: str, lengths: tuple[int, ...]
) -> list[WaveCase]:
    cases = []
    for i in range(count):
        cycle, length_index = divmod(i, len(lengths))
        strength = (0.28, 0.82) if (cycle + length_index) % 2 else (1.40, 1.98)
        cases.append(
            build_case(
                f"{split}_{i}",
                (19, 34),
                lengths[length_index],
                float(rng.uniform(*strength)),
                float(rng.uniform(-3.67, -3.51)),
                float(rng.uniform(0.90, 1.10)),
                float(rng.uniform(0.085, 0.125)),
            )
        )
    return cases


def _reference(case: WaveCase) -> tuple[np.ndarray, np.ndarray, str]:
    h = build_hamiltonian(case.lattice, case.params, case.impurities, case.vm)
    y, x = np.indices((case.lattice.ny, case.lattice.nx))
    gauge = sp.diags(np.repeat((-1.0) ** (x + y).ravel(), 2))
    block = (gauge @ chiral_block(h) @ gauge).tocsr()
    singular, left, right = reference_svd(block)
    if (
        max(
            np.linalg.norm(block @ right[:, 0] - singular[0] * left[:, 0]),
            np.linalg.norm(block.T @ left[:, 0] - singular[0] * right[:, 0]),
        )
        > 1e-7
    ):
        raise RuntimeError(f"Chiral SVD reference failed for {case.name}")
    if case.name == "spin_defect":
        phase = "defect"
    else:
        ribbon = Ribbon(case.params, case.vm, case.pitch, ny=case.lattice.ny)
        gap, _ = band_gap(ribbon, n_k=61)
        phase = phase_of(majorana_number(ribbon), gap, case.params.delta)
    fields = np.stack((left[:, 0], right[:, 0]))
    return singular, fields.reshape(2, case.lattice.ny, case.lattice.nx, 2), phase


def _test_cases() -> list[WaveCase]:
    common = (1.55, -3.60, 1.00)
    return [
        build_case(f"length_{length}", (21, 54), length, *common)
        for length in (18, 26, 34, 42)
    ] + [
        build_case("long_62", (25, 78), 62, *common),
        build_case("trivial_18", (19, 34), 18, 0.48, -3.58, 0.98),
        build_case("trivial_28", (23, 42), 28, 0.64, -3.56, 1.04),
        build_case("pitch_shift", (19, 34), 23, 1.49, -3.65, 1.24),
        build_case("gap_shift", (19, 34), 24, *common, delta=0.15),
        build_case("spin_defect", (21, 54), 28, *common, defect=1.1),
    ]


def _plot(
    rows: list[dict[str, Scalar]], maps: dict[str, np.ndarray], out: Path
) -> None:
    labels = {
        "folded": "Folded spectrum",
        "folded_and_variance": "Folded spectrum + variance",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for method in dict.fromkeys(row["method"] for row in rows):
        data = [row for row in rows if row["method"] == method]
        lengths = [row for row in data if str(row["case"]).startswith("length_")]
        axes[0].semilogy(
            [row["length"] for row in lengths],
            [max(float(row["energy"]), 1e-14) for row in lengths],
            "o-",
            label=labels.get(str(method), str(method)),
        )
        axes[1].plot(
            [str(row["case"]) for row in data],
            [row["mean_overlap"] for row in data],
            "o-",
        )
        axes[2].semilogy(
            [str(row["case"]) for row in data],
            [max(float(row["residual"]), 1e-15) for row in data],
            "o-",
        )
    axes[0].set(xlabel="Chain length", ylabel="Lowest positive energy (t)")
    axes[1].set(ylabel="Mean squared chiral overlap", ylim=(-0.03, 1.04))
    axes[2].set(ylabel="Pair residual (t)")
    axes[0].legend(fontsize=8)
    for ax in axes[1:]:
        ax.tick_params(axis="x", labelrotation=65, labelsize=8)
    save_figure(fig, out / "wavefunction_accuracy.png")
    fig, axes = plt.subplots(
        len(maps), 2, figsize=(10, 2.3 * len(maps)), layout="constrained"
    )
    vmax = max(float(np.max(array)) for array in maps.values())
    norm = LogNorm(vmin=1e-4 * vmax, vmax=vmax, clip=True)
    for axis_row, (method, pair) in zip(axes, maps.items(), strict=True):
        for sector, axis in enumerate(axis_row):
            image = axis.imshow(pair[sector], norm=norm, cmap="magma")
            axis.set_title(f"{labels.get(method, method)} | sector {sector + 1}")
    fig.colorbar(image, ax=axes, label="Site probability")
    save_figure(fig, out / "length_34_density.png")


def run(args: Namespace, rng: np.random.Generator) -> None:
    """Compare direct wavefunction PINNs with SVD held-out evaluation."""
    train = _sample(rng, args.train_cases, "train", (12, 15, 20, 22, 25, 29))
    valid = _sample(rng, args.val_cases, "validation", (13, 17, 21, 27))
    coordinates = {
        case.name: _oscillatory_coordinates(case)
        for case in [*train, *valid]
        if args.oscillatory_features
    }
    models = {}
    for method, weight in (("folded", 0.0), ("folded_and_variance", 1.0)):
        torch.manual_seed(args.seed)
        model = FieldNetwork(12 if args.oscillatory_features else 8, 4)

        def loss(
            case: WaveCase, model: FieldNetwork = model, weight: float = weight
        ) -> Tensor:
            fields = predictions(model, case, coordinates.get(case.name))
            folded, variance, _ = objective(case, fields)
            return folded + weight * variance

        fit(
            model,
            lambda i: loss(train[i]),
            lambda i: loss(valid[i]),
            (len(train), len(valid)),
            epochs=args.epochs,
            seed=args.seed,
            out=args.out / method,
            polish=args.polish,
        )
        models[method] = model

    _evaluate(models, args.out, oscillatory=args.oscillatory_features)


@torch.no_grad()
def _evaluate(models: dict[str, FieldNetwork], out: Path, *, oscillatory: bool) -> None:
    rows: list[dict[str, Scalar]] = []
    maps = {}
    for case in _test_cases():
        singular, exact, phase = _reference(case)
        coordinates = _oscillatory_coordinates(case) if oscillatory else None
        fields_by_method = {
            "Chiral SVD": torch.from_numpy(exact),
            **{
                name: predictions(model, case, coordinates)
                for name, model in models.items()
            },
        }
        for name, fields in fields_by_method.items():
            folded, variance, energy = objective(case, fields)
            array = fields.numpy()
            overlap = (array * exact).sum(axis=(1, 2, 3)) ** 2
            density = (array**2).sum(axis=-1)
            error = abs(abs(energy.item()) - singular[0])
            rows.append(
                {
                    "case": case.name,
                    "method": name,
                    "ribbon_phase": phase,
                    "length": len(case.impurities),
                    "nx": case.lattice.nx,
                    "ny": case.lattice.ny,
                    "mu": case.params.mu,
                    "delta": float(case.params.delta.real),
                    "vm": case.vm,
                    "pitch": case.pitch,
                    "energy": abs(energy.item()),
                    "exact_energy": float(singular[0]),
                    "next_energy": float(singular[1]),
                    "energy_error": float(error),
                    "relative_energy_error": float(error / singular[0]),
                    "mean_overlap": float(overlap.mean()),
                    "worst_overlap": float(overlap.min()),
                    "density_l1": float(
                        np.abs(density - (exact**2).sum(axis=-1))
                        .sum(axis=(1, 2))
                        .mean()
                    ),
                    "folded": folded.item(),
                    "residual": variance.sqrt().item(),
                }
            )
            if case.name == "length_34":
                maps[name] = density
        logger.info(
            "Wavefunctions | {} | {} ribbon | exact E {:.6g}",
            case.name,
            phase,
            singular[0],
        )
    write_table(out / "benchmark.csv", rows)
    _plot(rows, maps, out)
