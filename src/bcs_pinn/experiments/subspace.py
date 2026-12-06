"""Train and benchmark a particle–hole-closed low-energy BdG subspace."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import torch
from loguru import logger
from scipy.sparse.linalg import splu
from torch import Tensor, nn
from torch.nn import functional

from bcs_pinn.experiments.bdg import (
    apply_clean_torch,
    apply_hamiltonian,
    clean_inverse,
    majorana_transform,
)
from bcs_pinn.experiments.cases import Case, ComplexArray, RealArray, build_case
from bcs_pinn.experiments.reporting import (
    Scalar,
    plot_training,
    run_parser,
    start_run,
    write_table,
)
from bcs_pinn.experiments.subspace_plots import plot_benchmark, plot_spectrum
from bernd.spectrum.low_energy import lowest_states

RANK = 4
LIFT_ETA = 0.01


def trial_basis(raw: Tensor, mask: Tensor, inverse: Tensor | None) -> Tensor:
    """Orthonormalise real Majorana trials, optionally lifting impurity sources."""
    transform = majorana_transform()
    ny, nx = mask.shape
    rank = raw.shape[-1]
    if inverse is not None:
        source = transform @ (raw * mask[..., None, None]).to(torch.complex128)
        # iG₀(iη) commutes with particle–hole conjugation.
        propagated = 1j * apply_clean_torch(source, inverse)
        raw = (transform.mH @ propagated).real
    q, _ = torch.linalg.qr(raw.reshape(-1, rank), mode="reduced")
    return torch.matmul(transform, q.reshape(ny, nx, 4, rank).to(torch.complex128))


class SubspaceNetwork(nn.Module):
    """Grid message passing with a coarse level and a real Majorana output."""

    def __init__(self, rank: int = RANK) -> None:
        super().__init__()
        self.rank = rank
        width = 20
        self.local = nn.Sequential(nn.Conv2d(10, width, 3, padding=1), nn.SiLU())
        self.coarse = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
        )
        self.output = nn.Sequential(
            nn.Conv2d(2 * width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, 4 * rank, 1),
        )

    def forward(self, features: Tensor, inverse: Tensor | None = None) -> Tensor:
        """Return an orthonormal Nambu basis from real Majorana columns."""
        return trial_basis(self.trial_columns(features), features[4], inverse)

    def trial_columns(self, features: Tensor) -> Tensor:
        """Return the grid encoder's unnormalised real Majorana columns."""
        local: Tensor = self.local(features.unsqueeze(0))
        pooled: Tensor = self.coarse(functional.avg_pool2d(local, 4, ceil_mode=True))
        coarse = functional.interpolate(
            pooled, size=local.shape[-2:], mode="bilinear", align_corners=False
        )
        columns: Tensor = self.output(torch.cat((local, coarse), dim=1))
        ny, nx = features.shape[-2:]
        return columns[0].permute(1, 2, 0).reshape(ny, nx, 4, self.rank).double()


def trace_loss(model: SubspaceNetwork, case: Case, inverse: Tensor | None) -> Tensor:
    """Evaluate the lowest-magnitude variational objective without labels."""
    onsite = torch.from_numpy(case.clean_onsite + case.potential).reshape(
        *case.shape, 4, 4
    )
    applied = apply_hamiltonian(model(case.features, inverse), onsite, case.params.t)
    loss: Tensor = applied.abs().square().sum() / (model.rank * case.params.t**2)
    return loss


def train(
    model: SubspaceNetwork,
    training: list[Case],
    validation: list[Case],
    epochs: int,
    rng: np.random.Generator,
    out: Path,
    *,
    lift: bool,
) -> None:
    """Fit the trace objective and select the checkpoint by validation loss."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, 2e-4)
    history: list[dict[str, float]] = []
    checkpoint = out / "model.pt"
    best = float("inf")
    train_inverses = [_clean_lift(case, lift=lift) for case in training]
    val_inverses = [_clean_lift(case, lift=lift) for case in validation]
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        losses, gradients = [], []
        model.train()
        for index in rng.permutation(len(training)):
            optimizer.zero_grad(set_to_none=True)
            loss = trace_loss(model, training[index], train_inverses[index])
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(loss.item())
            gradients.append(gradient.item())
        model.eval()
        with torch.no_grad():
            valid = float(
                np.mean(
                    [
                        trace_loss(model, case, inverse).item()
                        for case, inverse in zip(validation, val_inverses, strict=True)
                    ]
                )
            )
        history.append(
            {
                "epoch": float(epoch),
                "train": float(np.mean(losses)),
                "validation": valid,
                "gradient_norm": float(np.mean(gradients)),
                "learning_rate": float(schedule.get_last_lr()[0]),
                "seconds": perf_counter() - started,
            }
        )
        logger.info(
            "Subspace epoch {:02d}/{} | train {:.5g} | validation {:.5g}",
            epoch,
            epochs,
            history[-1]["train"],
            valid,
        )
        if valid < best:
            best = valid
            torch.save(model.state_dict(), checkpoint)
        schedule.step()
    write_table(out / "history.csv", history)
    plot_training(history, out)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))


def _clean_lift(case: Case, *, lift: bool) -> Tensor | None:
    return torch.from_numpy(clean_inverse(case, 1j * LIFT_ETA)) if lift else None


@dataclass(frozen=True)
class RitzResult:
    """The Rayleigh–Ritz states and their full-space residuals."""

    energies: RealArray
    vectors: ComplexArray
    residuals: RealArray


def ritz(case: Case, basis: ComplexArray) -> RitzResult:
    """Diagonalise the exact projected Hamiltonian."""
    applied = case.matrix @ basis
    reduced = basis.conj().T @ applied
    energies, rotation = np.linalg.eigh((reduced + reduced.conj().T) / 2)
    vectors = basis @ rotation
    residuals = np.linalg.norm(applied @ rotation - vectors * energies, axis=0)
    return RitzResult(energies, vectors, residuals)


def _comparison(
    rng: np.random.Generator, model: SubspaceNetwork, case: Case, *, lift: bool
) -> tuple[list[dict[str, Scalar]], dict[str, np.ndarray]]:
    started = perf_counter()
    energies, vectors = lowest_states(case.matrix, RANK + 4)
    reference_time = perf_counter() - started
    order = np.argsort(np.abs(energies))
    selected = order[:RANK]
    cut_gap = abs(energies[order[RANK]]) - abs(energies[selected[-1]])
    keep = np.abs(energies) <= abs(energies[selected[-1]]) + 1e-8
    reference = np.linalg.qr(vectors[:, keep], mode="reduced")[0]
    targets = np.sort(energies[selected])

    started = perf_counter()
    inverse = _clean_lift(case, lift=lift)
    lift_time = perf_counter() - started
    with torch.no_grad():
        learned = model(case.features, inverse).reshape(-1, RANK).numpy()
    inference = perf_counter() - started
    started = perf_counter()
    raw = torch.from_numpy(rng.normal(size=(*case.shape, 4, RANK)))
    random_basis = trial_basis(raw, case.features[4], None).reshape(-1, RANK).numpy()
    random_time = perf_counter() - started
    starts = [("Learned", learned, inference), ("Random", random_basis, random_time)]
    if inverse is not None:
        started = perf_counter()
        lifted = trial_basis(raw, case.features[4], inverse).reshape(-1, RANK).numpy()
        starts.append(("Random lifted", lifted, lift_time + perf_counter() - started))

    # Applying both conjugate shifts gives an interior filter for H squared.
    started = perf_counter()
    shifted = case.matrix.astype(np.complex128).tocsc() - 0.02j * sp.eye(
        case.matrix.shape[0], format="csc"
    )
    lu = splu(shifted.tocsc())
    factor_time = perf_counter() - started
    rows: list[dict[str, Scalar]] = []
    learned_direct = ritz(case, learned)
    for method, basis, seconds in starts:
        started = perf_counter()
        for step in range(7):
            result = ritz(case, basis)
            overlap = np.linalg.norm(reference.conj().T @ result.vectors, "fro") ** 2
            rows.append(
                {
                    "case": case.name,
                    "family": case.family,
                    "nx": case.lattice.nx,
                    "ny": case.lattice.ny,
                    "mu": case.params.mu,
                    "vm": case.vm,
                    "method": method,
                    "step": step,
                    "overlap": float(overlap / RANK),
                    "max_ritz_residual": float(result.residuals.max()),
                    "pole_mae": float(np.mean(abs(result.energies - targets))),
                    "cut_gap": float(cut_gap),
                    "reference_seconds": reference_time,
                    "method_seconds": seconds
                    + (factor_time if step else 0.0)
                    + perf_counter()
                    - started,
                }
            )
            if step < 6:
                filtered = lu.solve(lu.solve(basis), trans="H")
                basis = np.linalg.qr(filtered, mode="reduced")[0]
    logger.info(
        "{} | {}×{} | cut gap {:.2e} | overlap learned {:.3f} → {:.3f}, "
        "best classical start after refinement {:.3f}",
        case.name,
        case.lattice.nx,
        case.lattice.ny,
        cut_gap,
        rows[0]["overlap"],
        rows[6]["overlap"],
        max(
            float(row["overlap"])
            for row in rows
            if row["step"] == 6 and row["method"] != "Learned"
        ),
    )
    arrays = {
        "exact_energies": energies[selected],
        "exact_vectors": vectors[:, selected],
        "learned_energies": learned_direct.energies,
        "learned_vectors": learned_direct.vectors,
        "learned_residuals": learned_direct.residuals,
        "sites": case.sites,
        "shape": np.asarray(case.shape),
    }
    return rows, arrays


def benchmark(
    model: SubspaceNetwork, rng: np.random.Generator, out: Path, *, lift: bool
) -> None:
    """Evaluate length, size, geometry and scattering-strength transfer."""
    cases = [
        build_case(rng, "long_helix_40", "helix", length=35, vm=1.5, mu=-3.6),
        build_case(rng, "long_fm_60", "fm", 60, 60, length=44, vm=1.5, mu=-3.6),
        build_case(rng, "held_out_ring", "ring", 60, 60, vm=1.5, mu=-3.6),
        build_case(
            rng, "long_helix_200", "helix", 200, 51, length=150, vm=1.5, mu=-3.6
        ),
    ]
    rows: list[dict[str, Scalar]] = []
    examples = {}
    for case in cases:
        metrics, arrays = _comparison(rng, model, case, lift=lift)
        rows.extend(metrics)
        examples[case.name] = arrays
        np.savez_compressed(
            out / f"{case.name}.npz",
            exact_energies=arrays["exact_energies"],
            exact_vectors=arrays["exact_vectors"],
            learned_energies=arrays["learned_energies"],
            learned_vectors=arrays["learned_vectors"],
            learned_residuals=arrays["learned_residuals"],
            sites=arrays["sites"],
            shape=arrays["shape"],
        )
    strengths = np.linspace(0.40, 2.60, 13)
    sweep = []
    for strength in strengths:
        case = build_case(
            np.random.default_rng(108),
            f"vm_{strength:.2f}",
            "helix",
            length=35,
            vm=float(strength),
            mu=-3.6,
        )
        energies, _ = lowest_states(case.matrix, RANK + 4)
        reference = np.sort(energies[np.argsort(abs(energies))[:RANK]])
        with torch.no_grad():
            basis = model(case.features, _clean_lift(case, lift=lift))
            basis = basis.reshape(-1, RANK).numpy()
        sweep.append([reference, ritz(case, basis).energies])
    np.savez_compressed(out / "strength_sweep.npz", vm=strengths, energies=sweep)
    write_table(out / "benchmark.csv", rows)
    plot_benchmark(rows, strengths, np.asarray(sweep), out)
    plot_spectrum(examples["long_helix_200"], out)


def main() -> None:
    """Run the subspace experiment on one reproducible split."""
    parser = run_parser(__doc__ or "", Path("results/runs/bdg_subspace"))
    parser.add_argument(
        "--raw-basis", action="store_true", help="Ablate exact clean propagation."
    )
    args = parser.parse_args()
    rng = start_run(args)
    training = [
        build_case(
            rng,
            f"train_{i}",
            "helix" if i % 2 else "fm",
            length=int(rng.choice(np.arange(14, 30, 2))),
        )
        for i in range(args.train_cases)
    ]
    validation = [
        build_case(
            rng,
            f"val_{i}",
            "helix" if i % 2 else "fm",
            length=int(rng.choice(np.arange(15, 30, 2))),
        )
        for i in range(args.val_cases)
    ]
    logger.info(
        "Subspace split | {} training, {} validation", len(training), len(validation)
    )
    model = SubspaceNetwork()
    logger.info("Trainable parameters {}", sum(p.numel() for p in model.parameters()))
    lift = not args.raw_basis
    train(model, training, validation, args.epochs, rng, args.out, lift=lift)
    benchmark(model, np.random.default_rng(args.seed + 100), args.out, lift=lift)
    logger.success("Subspace outputs saved to {}", args.out)


if __name__ == "__main__":
    main()
