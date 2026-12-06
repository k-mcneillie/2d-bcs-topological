"""Train a Dyson-structured preconditioner and benchmark right-preconditioned GMRES."""

from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import torch
from loguru import logger
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, gmres, splu
from torch import Tensor, nn

from bcs_pinn.experiments.bdg import (
    apply_clean,
    apply_clean_torch,
    apply_hamiltonian,
    clean_inverse,
)
from bcs_pinn.experiments.cases import Case, ComplexArray, build_case
from bcs_pinn.experiments.preconditioner_plots import (
    plot_action_map,
    plot_benchmark,
    plot_ldos,
)
from bcs_pinn.experiments.reporting import (
    Scalar,
    plot_training,
    run_parser,
    start_run,
    write_table,
)

TOLERANCE = 1e-8
RESTART = 40
RESTART_CYCLES = 5
Apply = Callable[[ComplexArray], ComplexArray]


class PreconditionerNetwork(nn.Module):
    """Predict source-independent 4x4 scattering corrections at each site."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(12, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
        )
        self.output = nn.Conv2d(16, 32, 1)
        nn.init.zeros_(self.output.weight)
        assert self.output.bias is not None
        nn.init.zeros_(self.output.bias)

    def forward(self, features: Tensor, z: complex) -> Tensor:
        """Return complex coefficient blocks using real graph features."""
        ny, nx = features.shape[-2:]
        energy = features.new_full((1, ny, nx), z.real)
        broadening = features.new_full((1, ny, nx), np.log10(z.imag))
        encoded = self.encoder(torch.cat((features, energy, broadening)).unsqueeze(0))
        output: Tensor = self.output(encoded)
        channels = output[0].permute(1, 2, 0).reshape(ny, nx, 4, 4, 2)
        return torch.view_as_complex(channels.contiguous().tanh())


def _probe_loss(
    model: PreconditionerNetwork, case: Case, z: complex, rng: np.random.Generator
) -> Tensor:
    ny, nx = case.shape
    probes = rng.choice([-1.0, 1.0], size=(ny, nx, 4, 3)).astype(np.complex128)
    probes[..., 1] = 0
    site = int(rng.choice(case.sites))
    probes[site // nx, site % nx, rng.integers(4), 1] = 1
    rhs = torch.from_numpy(probes)
    inverse = torch.from_numpy(clean_inverse(case, z))
    potential = torch.from_numpy(case.potential).reshape(ny, nx, 4, 4)
    onsite = potential + torch.from_numpy(case.clean_onsite)
    with torch.no_grad():
        # One unlearned right-GMRES step produces a physical Krylov residual.
        clean = apply_clean_torch(rhs, inverse)
        applied = z * clean - apply_hamiltonian(clean, onsite, case.params.t)
        v, b = applied[..., 2], rhs[..., 2]
        rhs[..., 2] = b - v * (
            torch.vdot(v.flatten(), b.flatten()) / v.abs().square().sum()
        )
        clean = apply_clean_torch(rhs, inverse)
    coefficients = model(case.features, z).to(torch.complex128)
    correction = apply_clean_torch(coefficients @ (potential @ clean), inverse)
    solution = clean + correction
    residual = rhs - z * solution + apply_hamiltonian(solution, onsite, case.params.t)
    squared_error = residual.abs().square().sum((0, 1, 2))
    squared_norm = rhs.abs().square().sum((0, 1, 2)).clamp_min(1e-24)
    return (squared_error / squared_norm).mean()


def train(
    model: PreconditionerNetwork,
    training: list[Case],
    validation: list[Case],
    epochs: int,
    rng: np.random.Generator,
    out: Path,
) -> None:
    """Fit a residual loss with an annealed training broadening range."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, 2e-4)
    checkpoint = out / "model.pt"
    best = float("inf")
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        losses, gradients = [], []
        model.train()
        eta_floor = -1.8 - 1.2 * epoch / epochs
        for index in rng.permutation(len(training)):
            z = complex(rng.uniform(-0.11, 0.11), 10 ** rng.uniform(eta_floor, -1.1))
            optimizer.zero_grad(set_to_none=True)
            loss = _probe_loss(model, training[index], z, rng)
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
                        _probe_loss(
                            model,
                            case,
                            complex(0.03 * (-1) ** i, (0.03, 0.01, 0.003)[i % 3]),
                            np.random.default_rng(400 + i),
                        ).item()
                        for i, case in enumerate(validation)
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
            "Preconditioner epoch {:02d}/{} | train {:.5g} | validation {:.5g}",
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


def build_applications(
    model: PreconditionerNetwork, case: Case, z: complex
) -> tuple[Apply, Apply, float, float]:
    """Build the fixed linear clean and learned right preconditioners."""
    started = perf_counter()
    inverse = clean_inverse(case, z)
    clean_time = perf_counter() - started
    ny, nx = case.shape
    started = perf_counter()
    with torch.no_grad():
        coefficients = model(case.features, z).numpy().astype(np.complex128)
    correction = coefficients @ case.potential.reshape(ny, nx, 4, 4)
    learned_time = clean_time + perf_counter() - started

    def clean(rhs: ComplexArray) -> ComplexArray:
        return apply_clean(rhs.reshape(ny, nx, 4, -1), inverse).reshape(rhs.shape)

    def learned(rhs: ComplexArray) -> ComplexArray:
        first = apply_clean(rhs.reshape(ny, nx, 4, -1), inverse)
        return (first + apply_clean(correction @ first, inverse)).reshape(rhs.shape)

    return clean, learned, clean_time, learned_time


def solve_gmres(
    matrix: sp.csc_matrix, rhs: ComplexArray, apply: Apply | None
) -> tuple[ComplexArray, list[float], int]:
    """Solve the right-preconditioned system and return its residual history."""
    matvec = matrix.dot if apply is None else lambda v: matrix @ apply(v)
    operator = LinearOperator(matrix.shape, matvec=matvec, dtype=np.complex128)
    residuals: list[float] = []
    value, info = gmres(
        operator,
        rhs,
        rtol=TOLERANCE,
        restart=RESTART,
        maxiter=RESTART_CYCLES,
        callback=residuals.append,
        callback_type="pr_norm",
    )
    return (value if apply is None else apply(value)), residuals, info


def exact_scattering(case: Case, clean: Apply) -> Apply:
    """Factor the dense impurity-space equation for an exact comparison."""
    orbitals = (4 * case.sites[:, None] + np.arange(4)).ravel()
    blocks = case.potential[case.sites]
    k = len(orbitals)
    kernel = np.empty((k, k), dtype=np.complex128)
    for start in range(0, k, 48):
        columns = orbitals[start : start + 48]
        probes = np.zeros((case.matrix.shape[0], len(columns)), dtype=np.complex128)
        probes[columns, np.arange(len(columns))] = 1
        kernel[:, start : start + len(columns)] = clean(probes)[orbitals]
    interaction = (blocks @ kernel.reshape(-1, 4, k)).reshape(k, k)
    factors = lu_factor(np.eye(k) - interaction)

    def solve(rhs: ComplexArray) -> ComplexArray:
        first = clean(rhs)
        v_first = (blocks @ first[orbitals].reshape(-1, 4, 1)).reshape(k)
        correction = np.zeros_like(first)
        correction[orbitals] = lu_solve(factors, v_first)
        return first + clean(correction)

    return solve


def shifted_matrix(case: Case, z: complex) -> sp.csc_matrix:
    """Assemble the sparse shifted operator used by all methods."""
    return (z * sp.eye(case.matrix.shape[0], format="csc") - case.matrix).tocsc()


def _metrics(
    case: Case,
    z: complex,
    method: str,
    residual: float,
    error: float,
    setup: float,
    solve: float,
    iterations: int,
    info: int,
    fallback: float = 0.0,
    verified_residual: float | None = None,
) -> dict[str, Scalar]:
    return {
        "case": case.name,
        "family": case.family,
        "nx": case.lattice.nx,
        "ny": case.lattice.ny,
        "impurities": len(case.sites),
        "omega": z.real,
        "eta": z.imag,
        "method": method,
        "iterations": iterations,
        "info": info,
        "relative_residual": residual,
        "verified_relative_residual": (
            residual if verified_residual is None else verified_residual
        ),
        "raw_relative_error": error,
        "setup_seconds": setup,
        "solve_seconds": solve,
        "fallback_seconds": fallback,
        "total_seconds": setup + solve + fallback,
    }


def compare(
    model: PreconditionerNetwork,
    case: Case,
    z: complex,
    out: Path,
) -> tuple[list[dict[str, Scalar]], dict[str, list[float]]]:
    """Time single-source solves, verify true residuals and account for fallback."""
    matrix = shifted_matrix(case, z)
    source = 4 * int(case.sites[len(case.sites) // 2])
    rhs = np.zeros(matrix.shape[0], dtype=np.complex128)
    rhs[source] = 1
    started = perf_counter()
    lu = splu(matrix)
    setup_lu = perf_counter() - started
    started = perf_counter()
    reference: ComplexArray = lu.solve(rhs)
    solve_lu = perf_counter() - started
    norm = np.linalg.norm(reference)
    rows = [
        _metrics(
            case,
            z,
            "Sparse LU",
            float(np.linalg.norm(matrix @ reference - rhs)),
            0.0,
            setup_lu,
            solve_lu,
            0,
            0,
        )
    ]
    clean, learned, setup_clean, setup_learned = build_applications(model, case, z)
    histories = {}
    for name, apply, setup in (
        ("GMRES", None, 0.0),
        ("Clean GMRES", clean, setup_clean),
        ("Learned GMRES", learned, setup_learned),
    ):
        started = perf_counter()
        value, history, info = solve_gmres(matrix, rhs, apply)
        seconds = perf_counter() - started
        residual = float(np.linalg.norm(matrix @ value - rhs))
        error = float(np.linalg.norm(value - reference) / norm)
        fallback = 0.0
        verified_residual = None
        if name == "Learned GMRES":
            verified = value
            if info or not np.isfinite(residual) or residual > 2 * TOLERANCE:
                started = perf_counter()
                verified = splu(matrix).solve(rhs)
                fallback = perf_counter() - started
            verified_residual = float(np.linalg.norm(matrix @ verified - rhs))
            np.savez_compressed(
                out / f"{case.name}_eta_{z.imag:g}.npz",
                reference=reference.reshape(*case.shape, 4),
                learned=verified.reshape(*case.shape, 4),
                raw=value.reshape(*case.shape, 4),
                z=z,
                sites=case.sites,
                source=source,
            )
        rows.append(
            _metrics(
                case,
                z,
                name,
                residual,
                error,
                setup,
                seconds,
                len(history),
                info,
                fallback,
                verified_residual,
            )
        )
        histories[name] = history
        logger.info(
            "{} | η={:.3g} | {} {:3d} iters | residual {:.2e} | {:.3f}s{}",
            case.name,
            z.imag,
            name,
            len(history),
            residual,
            setup + seconds + fallback,
            " including LU fallback" if fallback else "",
        )
    started = perf_counter()
    solve = exact_scattering(case, clean)
    factor = setup_clean + perf_counter() - started
    started = perf_counter()
    value = solve(rhs)
    seconds = perf_counter() - started
    rows.append(
        _metrics(
            case,
            z,
            "Exact T-matrix",
            float(np.linalg.norm(matrix @ value - rhs)),
            float(np.linalg.norm(reference - value) / norm),
            factor,
            seconds,
            0,
            0,
        )
    )
    return rows, histories


def ldos_sweep(model: PreconditionerNetwork, case: Case, eta: float, out: Path) -> None:
    """Validate electron LDOS at a point across an energy sweep."""
    energies = np.linspace(-0.11, 0.11, 23)
    site = int(case.sites[len(case.sites) // 2])
    orbitals = 4 * site + np.arange(2)
    rhs = np.zeros((case.matrix.shape[0], 2), dtype=np.complex128)
    rhs[orbitals, np.arange(2)] = 1
    reference, learned, raw, fallback = [], [], [], []
    for energy in energies:
        z = complex(energy, eta)
        matrix = shifted_matrix(case, z)
        oracle: ComplexArray = splu(matrix).solve(rhs)
        _, apply, _, _ = build_applications(model, case, z)
        values, raw_values = [], []
        failures = 0
        for i, orbital in enumerate(orbitals):
            value, _, info = solve_gmres(matrix, rhs[:, i], apply)
            raw_values.append(value[orbital])
            residual = np.linalg.norm(matrix @ value - rhs[:, i])
            if info or not np.isfinite(residual) or residual > 2 * TOLERANCE:
                value = oracle[:, i]
                failures += 1
            values.append(value[orbital])
        reference.append(oracle[orbitals, np.arange(2)])
        learned.append(values)
        raw.append(raw_values)
        fallback.append(failures)
    logger.info(
        "LDOS sweep {} | {} LU fallbacks over {} columns",
        case.name,
        sum(fallback),
        2 * len(energies),
    )
    exact = np.asarray(reference)
    actual = np.asarray(learned)
    raw_diagonal = np.asarray(raw)
    np.savez_compressed(
        out / f"ldos_sweep_{case.name}.npz",
        energies=energies,
        exact=exact,
        learned=actual,
        raw=raw_diagonal,
        fallback=fallback,
        site=site,
        eta=eta,
    )
    plot_ldos(
        energies,
        exact,
        actual,
        raw_diagonal,
        np.asarray(fallback),
        out / f"ldos_and_green_accuracy_{case.name}.png",
    )


def benchmark(
    model: PreconditionerNetwork, rng: np.random.Generator, out: Path
) -> None:
    """Compare solvers on unseen disorder, an unseen ring and smaller eta."""
    cases = [
        build_case(rng, "dense_40", "disorder", vm=0.9, density=0.17),
        build_case(rng, "dense_60", "disorder", 60, 60, vm=0.9, density=0.10),
        build_case(rng, "held_out_ring", "ring", vm=1.6, mu=-3.6),
    ]
    rows: list[dict[str, Scalar]] = []
    traces: list[dict[str, Scalar]] = []
    for case in cases:
        for eta in (0.03, 0.01, 0.003):
            metrics, histories = compare(model, case, complex(0.025, eta), out)
            rows.extend(metrics)
            for method, history in histories.items():
                traces.extend(
                    {
                        "case": case.name,
                        "eta": eta,
                        "method": method,
                        "iteration": i,
                        "relative_residual": residual,
                    }
                    for i, residual in enumerate(history, start=1)
                )
    write_table(out / "benchmark.csv", rows)
    write_table(out / "convergence.csv", traces)
    plot_benchmark(rows, traces, out)
    ldos_sweep(model, cases[0], 0.03, out)
    ldos_sweep(model, cases[-1], 0.007, out)
    plot_action_map(out)


def main() -> None:
    """Run the Green-function preconditioning experiment."""
    args = run_parser(
        __doc__ or "", Path("results/runs/bdg_preconditioner")
    ).parse_args()
    rng = start_run(args)
    training = [
        build_case(rng, f"train_{i}", "disorder" if i % 3 else "helix")
        for i in range(args.train_cases)
    ]
    validation = [
        build_case(rng, f"val_{i}", "disorder" if i % 3 else "helix")
        for i in range(args.val_cases)
    ]
    logger.info(
        "Preconditioner split | {} training, {} validation",
        len(training),
        len(validation),
    )
    model = PreconditionerNetwork()
    logger.info("Trainable parameters {}", sum(p.numel() for p in model.parameters()))
    train(model, training, validation, args.epochs, rng, args.out)
    benchmark(model, np.random.default_rng(args.seed + 100), args.out)
    logger.success("Preconditioner outputs saved to {}", args.out)


if __name__ == "__main__":
    main()
