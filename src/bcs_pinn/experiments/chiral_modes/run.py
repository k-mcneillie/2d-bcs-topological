"""Train coplanar chiral trial spaces and compare them with numerical SVD."""

from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from loguru import logger
from scipy.linalg import eigh
from scipy.optimize import minimize

from bcs_pinn.experiments.chiral_modes.model import (
    MODELS,
    ChiralSources,
    endpoint_sources,
)
from bcs_pinn.experiments.chiral_modes.physics import (
    Chain,
    RealArray,
    build_chain,
    folded_ritz,
    reference_svd,
)
from bcs_pinn.experiments.chiral_modes.plots import plot_results
from bcs_pinn.experiments.reporting import (
    Scalar,
    _positive_int,
    plot_training,
    run_parser,
    start_run,
    write_table,
)


def split(seed: int, size: int, group: str, lengths: tuple[int, ...]) -> list[Chain]:
    """Sample configurations with disjoint lengths across training and validation."""
    rng = np.random.default_rng(seed)
    return [
        build_chain(
            f"{group}_{i}",
            group,
            40,
            27,
            lengths[i % len(lengths)],
            float(rng.uniform(1.2, 2.1)),
            float(rng.uniform(-3.72, -3.37)),
            float(rng.uniform(0.88, 1.12)),
        )
        for i in range(size)
    ]


def held_out() -> list[Chain]:
    """Expose the unseen-length, pitch, lattice-size and weak-scattering axes."""
    specs = (
        ("length_18", "length", 40, 27, 18, 1.55, -3.60, 1.00),
        ("length_26", "length", 40, 27, 26, 1.65, -3.55, 1.06),
        ("pitch_low", "pitch", 40, 27, 23, 1.55, -3.60, 0.80),
        ("pitch_high", "pitch", 40, 27, 23, 1.60, -3.55, 1.21),
        ("long_46", "size", 60, 33, 46, 1.55, -3.60, 1.00),
        ("long_58", "size", 74, 35, 58, 1.65, -3.60, 0.98),
        ("long_75", "size", 100, 41, 75, 1.55, -3.60, 1.00),
        ("weak_scatterer", "weak", 40, 27, 19, 0.30, -3.60, 1.00),
    )
    return [build_chain(*spec) for spec in specs]


def train(
    model: ChiralSources,
    training: list[Chain],
    validation: list[Chain],
    *,
    seed: int,
    epochs: int,
    out: Path,
) -> list[dict[str, float]]:
    """Optimise the two smallest folded Rayleigh quotients without SVD labels."""
    out.mkdir(parents=True)
    rng = np.random.default_rng(seed + 451)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs, 1e-4)
    history: list[dict[str, float]] = []
    best = np.inf
    checkpoint = out / "model.pt"
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        losses, gradients = [], []
        model.train()
        for index in rng.permutation(len(training)):
            case = training[index]
            eigenvalues, _ = folded_ritz(case, model(case))
            loss = eigenvalues.mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            losses.append(loss.item())
            gradients.append(grad.item())
        model.eval()
        with torch.no_grad():
            valid = float(
                np.mean(
                    [
                        folded_ritz(case, model(case))[0].mean().item()
                        for case in validation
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
                "seconds": perf_counter() - start,
            }
        )
        if valid < best:
            best = valid
            torch.save(model.state_dict(), checkpoint)
        if epoch == 1 or epoch % 8 == 0 or epoch == epochs:
            logger.info(
                "{} seed {} epoch {}/{} | train {:.3g} | val {:.3g}",
                model.name,
                seed,
                epoch,
                epochs,
                history[-1]["train"],
                valid,
            )
        schedule.step()
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    write_table(out / "history.csv", history)
    plot_training(history, out)
    return history


def _direct_variational(folded: RealArray, start: RealArray) -> RealArray:
    def objective(v: RealArray) -> tuple[float, RealArray]:
        hv = folded @ v
        norm = float(v @ v)
        value = float(v @ hv / norm)
        return value, 2 * (hv - value * v) / norm

    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 120, "gtol": 1e-11, "ftol": 1e-15},
    )
    return np.asarray(result.x / np.linalg.norm(result.x))


def _end_weight(case: Chain, mode: RealArray) -> float:
    density = (mode.reshape(case.ny, case.nx, 2) ** 2).sum(axis=(0, 2))
    left, right = case.sites[[0, -1]] % case.nx
    radius = max(3, case.length // 6)
    return float(
        density[max(0, left - radius) : left + radius + 1].sum()
        + density[max(0, right - radius) : right + radius + 1].sum()
    )


def _measure(
    case: Chain,
    method: str,
    seed: int,
    vectors: tuple[RealArray, RealArray],
    reference: tuple[RealArray, RealArray],
    singular: RealArray,
    seconds: float,
) -> dict[str, Scalar]:
    left, right = vectors
    bv, btu = case.block @ right, case.block.T @ left
    signed = float(left @ bv)
    overlap = np.asarray(
        [abs(a @ b) ** 2 for a, b in zip(vectors, reference, strict=True)]
    )
    density_l1 = np.mean(
        [
            np.abs(
                (a.reshape(-1, 2) ** 2).sum(axis=1)
                - (b.reshape(-1, 2) ** 2).sum(axis=1)
            ).sum()
            for a, b in zip(vectors, reference, strict=True)
        ]
    )
    return {
        "case": case.name,
        "group": case.group,
        "length": case.length,
        "nx": case.nx,
        "ny": case.ny,
        "mu": case.mu,
        "vm": case.vm,
        "pitch_ratio": case.pitch_ratio,
        "method": method,
        "seed": seed,
        "overlap": float(overlap.mean()),
        "worst_overlap": float(overlap.min()),
        "density_l1": float(density_l1),
        "end_weight_error": float(
            np.mean(
                [
                    abs(_end_weight(case, a) - _end_weight(case, b))
                    for a, b in zip(vectors, reference, strict=True)
                ]
            )
        ),
        "pair_energy": abs(signed),
        "exact_energy": float(singular[0]),
        "abs_energy_error": abs(abs(signed) - float(singular[0])),
        "cut_gap": float(singular[1] - singular[0]),
        "pair_residual": float(
            max(
                np.linalg.norm(bv - signed * left), np.linalg.norm(btu - signed * right)
            )
        ),
        "seconds": seconds,
        "lift_setup_seconds": 0.0 if method == "Reference SVD" else case.setup_seconds,
        "total_seconds": seconds
        + (0.0 if method == "Reference SVD" else case.setup_seconds),
    }


def benchmark(
    cases: list[Chain], models: dict[int, list[ChiralSources]], rank: int, out: Path
) -> list[dict[str, Scalar]]:
    """Score raw, gauge-invariant singular-vector predictions on identical cases."""
    rng = np.random.default_rng(981)
    results: list[dict[str, Scalar]] = []
    maps: dict[str, np.ndarray] = {}
    for case in cases:
        start = perf_counter()
        singular, left, right = reference_svd(case.block)
        reference = (left[:, 0], right[:, 0])
        reference_seconds = perf_counter() - start
        if (
            max(
                np.linalg.norm(case.block @ reference[1] - singular[0] * reference[0]),
                np.linalg.norm(
                    case.block.T @ reference[0] - singular[0] * reference[1]
                ),
            )
            > 1e-7
        ):
            raise RuntimeError(f"Inaccurate chiral SVD on {case.name}")
        results.append(
            _measure(
                case,
                "Reference SVD",
                -1,
                reference,
                reference,
                singular,
                reference_seconds,
            )
        )

        candidates: list[tuple[str, int, RealArray, float]] = []
        if case.name == "long_75":
            maps["Reference SVD"] = np.asarray(reference).reshape(
                2, case.ny, case.nx, 2
            )
            maps["sites"] = case.sites
        width = 2 * case.length
        start = perf_counter()
        random = torch.from_numpy(rng.normal(size=(2, width, rank)))
        _, random_mode = folded_ritz(case, random)
        candidates.append(
            ("Random sources", -1, random_mode.numpy(), perf_counter() - start)
        )

        start = perf_counter()
        _, fixed = folded_ritz(case, endpoint_sources(case.length, rank))
        candidates.append(
            ("Fixed endpoints", -1, fixed.numpy(), perf_counter() - start)
        )

        start = perf_counter()
        direct = np.stack(
            [
                _direct_variational(form, guess)
                for form, guess in zip(case.folded.numpy(), fixed.numpy(), strict=True)
            ]
        )
        candidates.append(("Direct variational", -1, direct, perf_counter() - start))

        start = perf_counter()
        full = np.stack(
            [
                eigh(form, subset_by_index=(0, 0))[1][:, 0]
                for form in case.folded.numpy()
            ]
        )
        candidates.append(("Full lifted solve", -1, full, perf_counter() - start))

        for seed, seed_models in models.items():
            for model in seed_models:
                start = perf_counter()
                with torch.no_grad():
                    _, prediction = folded_ritz(case, model(case))
                candidates.append(
                    (model.name, seed, prediction.numpy(), perf_counter() - start)
                )
        for method, seed, coefficients, seconds in candidates:
            vectors = (case.lifts[0] @ coefficients[0], case.lifts[1] @ coefficients[1])
            results.append(
                _measure(case, method, seed, vectors, reference, singular, seconds)
            )
            if case.name == "long_75" and seed in (-1, min(models)):
                maps[method] = np.asarray(vectors).reshape(2, case.ny, case.nx, 2)
        logger.info(
            "{} | σ₀ {:.3g} | gap to σ₁ {:.3g} | full lift overlap {:.4f}",
            case.name,
            singular[0],
            singular[1] - singular[0],
            next(
                r["overlap"]
                for r in results
                if r["case"] == case.name and r["method"] == "Full lifted solve"
            ),
        )
    write_table(out / "benchmark.csv", results)
    np.savez_compressed(
        out / "long_chain_modes.npz",
        sites=maps["sites"],
        reference=maps["Reference SVD"],
        full_lift=maps["Full lifted solve"],
        direct_variational=maps["Direct variational"],
        fixed_endpoints=maps["Fixed endpoints"],
        random_sources=maps["Random sources"],
        gnn=maps["gnn"],
        fno=maps["fno"],
        transformer=maps["transformer"],
        endpoint=maps["endpoint"],
    )
    plot_results(results, maps, out)
    return results


def summarise(rows: list[dict[str, Scalar]], out: Path) -> None:
    """Report raw accuracy alongside non-encoder baselines."""
    methods: dict[str, list[dict[str, Scalar]]] = defaultdict(list)
    for row in rows:
        methods[str(row["method"])].append(row)
    results = []
    for method, group in methods.items():
        summary: dict[str, Scalar] = {"method": method, "cases_and_seeds": len(group)}
        for key in (
            "overlap",
            "worst_overlap",
            "density_l1",
            "end_weight_error",
            "abs_energy_error",
            "pair_residual",
            "seconds",
            "total_seconds",
        ):
            summary[f"median_{key}"] = float(np.median([float(r[key]) for r in group]))
        summary["minimum_overlap"] = min(float(row["overlap"]) for row in group)
        results.append(summary)
        logger.info(
            "{} | median overlap {:.5f} | worst {:.5f} | density L1 {:.3g}",
            method,
            summary["median_overlap"],
            summary["minimum_overlap"],
            summary["median_density_l1"],
        )
    write_table(out / "summary.csv", results)


def main() -> None:
    """Run a label-free coplanar training and held-out SVD benchmark."""
    parser = run_parser(__doc__ or "", Path("results/runs/bdg_chiral_modes"))
    parser.add_argument("--rank", type=_positive_int, default=8)
    parser.add_argument("--repeats", type=_positive_int, default=3)
    args = parser.parse_args()
    if args.rank > 32:
        parser.error(
            "--rank must fit the shortest training chain (32 impurity orbitals)"
        )
    start_run(args)
    training = split(231, args.train_cases, "train", (16, 20, 24, 28))
    validation = split(232, args.val_cases, "validation", (17, 21, 25, 29))
    cases = held_out()
    models: dict[int, list[ChiralSources]] = defaultdict(list)
    for seed in range(args.seed, args.seed + args.repeats):
        for name in MODELS:
            torch.manual_seed(seed)
            model = ChiralSources(name, args.rank)
            train(
                model,
                training,
                validation,
                seed=seed,
                epochs=args.epochs,
                out=args.out / f"seed_{seed}" / name,
            )
            models[seed].append(model)
    summarise(benchmark(cases, models, args.rank, args.out), args.out)
    logger.success("Saved chiral mode comparison to {}", args.out)
