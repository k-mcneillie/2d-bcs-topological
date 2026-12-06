"""Compare all initial guesses at matched sources, shifts and residual tolerance."""

from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
import torch
from loguru import logger
from scipy.sparse.linalg import splu

from bcs_pinn.experiments.bdg import clean_inverse
from bcs_pinn.experiments.cases import Case, ComplexArray, build_case
from bcs_pinn.experiments.operator_comparison.operators import (
    Basis,
    LearnedOperator,
    Problem,
    Query,
    coarse_action,
    make_query,
)
from bcs_pinn.experiments.operator_comparison.refinement import (
    TOLERANCE,
    ImpurityRefiner,
    random_basis,
    recycled_basis,
)
from bcs_pinn.experiments.operator_comparison.training import sources
from bcs_pinn.experiments.preconditioner import exact_scattering, shifted_matrix
from bcs_pinn.experiments.reporting import Scalar, write_table


class InitialGuess(NamedTuple):
    """A cached encoding and its action across frequencies and sources."""

    name: str
    setup_seconds: float
    action: Callable[[Query], torch.Tensor]


class Comparison(NamedTuple):
    """One matched query batch and its direct sparse-LU reference."""

    problem: Problem
    matrix: sp.csc_matrix
    query: Query
    rhs: ComplexArray
    reference: ComplexArray
    clean_setup: float
    inverse_setup: float
    seed: int
    source: int


def test_cases() -> list[Case]:
    """Return fixed held-out chain, ring, separated-chain and disorder cases."""
    rng = np.random.default_rng(215)
    return [
        build_case(rng, "helix_40", "helix", 40, 40, length=35, vm=1.5, mu=-3.6),
        build_case(
            rng, "long_helix_200", "helix", 200, 51, length=150, vm=1.5, mu=-3.6
        ),
        build_case(rng, "ring_40", "ring", 40, 40, vm=1.6, mu=-3.6),
        build_case(rng, "separated_60", "double", 60, 60, length=36, vm=1.5, mu=-3.6),
        build_case(rng, "disorder_48", "disorder", 48, 48, vm=0.9, density=0.11),
    ]


def initial_guesses(
    problem: Problem, rank: int, models: list[LearnedOperator]
) -> list[InitialGuess]:
    """Encode classical and learned initial guesses at matched rank."""

    def clean(query: Query) -> torch.Tensor:
        return query.clean

    rng = np.random.default_rng(417)
    start = perf_counter()
    random = random_basis(problem, rank, rng)
    random_seconds = problem.lift_seconds + perf_counter() - start
    start = perf_counter()
    recycled = recycled_basis(problem, rank, rng)
    recycled_seconds = perf_counter() - start
    guesses = [
        InitialGuess("Clean", 0.0, clean),
        InitialGuess("Random lift", random_seconds, lambda q: coarse_action(random, q)),
        InitialGuess(
            "Recycled Krylov", recycled_seconds, lambda q: coarse_action(recycled, q)
        ),
    ]
    for model in models:
        start = perf_counter()
        with torch.no_grad():
            encoded = model.encode(problem)
        setup = perf_counter() - start
        if model.name in ("grid", "gnn", "transformer"):
            setup += problem.lift_seconds
        if model.name in ("gnn", "transformer", "ngo"):
            setup += problem.graph_seconds

        def predict(
            query: Query,
            operator: LearnedOperator = model,
            basis: Basis | None = encoded,
        ) -> torch.Tensor:
            with torch.no_grad():
                value: torch.Tensor = operator(problem, query, basis)
            return value

        guesses.append(InitialGuess(model.name, setup, predict))
    return guesses


def _metrics(
    comparison: Comparison,
    method: str,
    raw: ComplexArray,
    verified: ComplexArray,
    *,
    iterations: list[int],
    fallback: int,
    setup_seconds: float,
    query_seconds: float,
    fallback_seconds: float,
) -> dict[str, Scalar]:
    rhs, reference = comparison.rhs, comparison.reference
    residual = np.linalg.norm(comparison.matrix @ raw - rhs, axis=0)
    verified_residual = np.linalg.norm(comparison.matrix @ verified - rhs, axis=0)
    relative_error = np.linalg.norm(raw - reference, axis=0) / np.linalg.norm(
        reference, axis=0
    )
    orbitals = 4 * comparison.source + np.arange(rhs.shape[1])
    diagonal_indices = orbitals, np.arange(rhs.shape[1])
    ref_ldos = float(-reference[diagonal_indices].imag.sum() / np.pi)
    raw_ldos = float(-raw[diagonal_indices].imag.sum() / np.pi)
    checked_ldos = float(-verified[diagonal_indices].imag.sum() / np.pi)
    case = comparison.problem.case
    return {
        "seed": comparison.seed,
        "case": case.name,
        "family": case.family,
        "nx": case.lattice.nx,
        "ny": case.lattice.ny,
        "impurities": len(case.sites),
        "source": comparison.source,
        "omega": comparison.query.z.real,
        "eta": comparison.query.z.imag,
        "method": method,
        "columns": rhs.shape[1],
        "iterations": sum(iterations),
        "fallback_columns": fallback,
        "raw_residual": float(residual.max()),
        "verified_residual": float(verified_residual.max()),
        "raw_relative_error": float(relative_error.max()),
        "verified_relative_error": float(
            (
                np.linalg.norm(verified - reference, axis=0)
                / np.linalg.norm(reference, axis=0)
            ).max()
        ),
        "reference_ldos": ref_ldos,
        "raw_ldos": raw_ldos,
        "verified_ldos": checked_ldos,
        "query_setup_seconds": setup_seconds,
        "query_solve_seconds": query_seconds,
        "fallback_seconds": fallback_seconds,
    }


def _check_guess(
    comparison: Comparison, refiner: ImpurityRefiner, guess: InitialGuess
) -> dict[str, Scalar]:
    query, matrix, rhs = comparison.query, comparison.matrix, comparison.rhs
    start = perf_counter()
    raw = guess.action(query).reshape(rhs.shape).numpy()
    clean = query.clean.reshape(rhs.shape).numpy()
    verified = np.empty_like(raw)
    iterations: list[int] = []
    failed = []
    for column in range(rhs.shape[1]):
        solution, count, info = refiner.solve(
            rhs[:, column], clean[:, column], raw[:, column]
        )
        error = np.linalg.norm(matrix @ solution - rhs[:, column])
        if info or not np.isfinite(error) or error > TOLERANCE * 1.01:
            failed.append(column)
        verified[:, column] = solution
        iterations.append(count)
    solve_seconds = perf_counter() - start
    fallback_seconds = 0.0
    if failed:
        # One factorisation serves both columns at this frequency.
        start = perf_counter()
        verified[:, failed] = splu(matrix).solve(rhs[:, failed])
        fallback_seconds = perf_counter() - start
    return _metrics(
        comparison,
        guess.name,
        raw,
        verified,
        iterations=iterations,
        fallback=len(failed),
        setup_seconds=comparison.clean_setup,
        query_seconds=solve_seconds,
        fallback_seconds=fallback_seconds,
    )


def _one_query(
    problem: Problem, z: complex, seed: int, guesses: list[InitialGuess]
) -> list[dict[str, Scalar]]:
    case = problem.case
    source = int(
        case.sites[len(case.sites) // 2] if case.family == "disorder" else case.sites[0]
    )
    rhs = sources(case, source)
    matrix = shifted_matrix(case, z)
    start = perf_counter()
    factor = splu(matrix)
    lu_setup = perf_counter() - start
    start = perf_counter()
    reference = factor.solve(rhs)
    lu_solve = perf_counter() - start
    start = perf_counter()
    inverse = clean_inverse(case, z)
    inverse_setup = perf_counter() - start
    query = make_query(problem, z, rhs, torch.from_numpy(inverse))
    refiner = ImpurityRefiner(problem, inverse)
    comparison = Comparison(
        problem,
        matrix,
        query,
        rhs,
        reference,
        perf_counter() - start,
        inverse_setup,
        seed,
        source,
    )
    rows = [
        _metrics(
            comparison,
            "Sparse LU",
            reference,
            reference,
            iterations=[],
            fallback=0,
            setup_seconds=lu_setup,
            query_seconds=lu_solve,
            fallback_seconds=0.0,
        )
    ]
    start = perf_counter()
    scatter = exact_scattering(case, refiner.clean)
    t_setup = perf_counter() - start + comparison.inverse_setup
    start = perf_counter()
    scattered = np.column_stack([scatter(column) for column in rhs.T])
    t_solve = perf_counter() - start
    rows.append(
        _metrics(
            comparison,
            "Exact T-matrix",
            scattered,
            scattered,
            iterations=[],
            fallback=0,
            setup_seconds=t_setup,
            query_seconds=t_solve,
            fallback_seconds=0.0,
        )
    )
    rows.extend(_check_guess(comparison, refiner, guess) for guess in guesses)
    if max(float(row["verified_residual"]) for row in rows) > TOLERANCE * 1.01:
        raise RuntimeError(f"Verification failed for {case.name} at z={z}")
    return rows


def benchmark(
    problems: list[Problem],
    models: list[LearnedOperator],
    rank: int,
    seed: int,
    frequencies: int,
    out: Path,
) -> list[dict[str, Scalar]]:
    """Run matched broadening and energy sweeps for one set of checkpoints."""
    cases: list[dict[str, Scalar]] = []
    encodings: list[dict[str, Scalar]] = []
    for problem in problems:
        guesses = initial_guesses(problem, rank, models)
        for guess in guesses:
            encodings.append(
                {
                    "seed": seed,
                    "case": problem.case.name,
                    "method": guess.name,
                    "encode_seconds": guess.setup_seconds,
                }
            )
        rows: list[dict[str, Scalar]] = []
        for eta in (0.006, 0.022):
            for omega in np.linspace(-0.075, 0.075, frequencies):
                rows.extend(_one_query(problem, complex(omega, eta), seed, guesses))
        cases.extend(rows)
        logger.info(
            "Seed {} {} | {} method-query rows | largest verified residual {:.2e}",
            seed,
            problem.case.name,
            len(rows),
            max(float(row["verified_residual"]) for row in rows),
        )
    times = {
        (row["case"], row["method"]): float(row["encode_seconds"]) for row in encodings
    }
    for row in cases:
        row["encode_seconds"] = times.get((row["case"], row["method"]), 0.0)
    write_table(out / "queries.csv", cases)
    write_table(out / "encodings.csv", encodings)
    return cases
