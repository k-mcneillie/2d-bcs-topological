"""Shared cases, probes, and training protocol for the five operator models."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from loguru import logger

from bcs_pinn.experiments.cases import Case, ComplexArray, Family, build_case
from bcs_pinn.experiments.operator_comparison.operators import (
    LearnedOperator,
    Problem,
    make_query,
    residual_loss,
)
from bcs_pinn.experiments.reporting import plot_training, write_table


def make_cases(case_seed: int, count: int, *, tuned: bool = False) -> list[Case]:
    """Generate reproducible training or validation configurations."""
    rng = np.random.default_rng(case_seed)
    families: tuple[Family, ...] = (
        ("helix", "fm", "disorder", "ring", "double")
        if tuned
        else ("helix", "fm", "disorder")
    )
    result = []
    for i in range(count):
        size = (28, 32, 36, 40)[i % 4] if tuned else (32, 40)[i % 2]
        strength = (
            (
                float(rng.uniform(0.45, 0.9))
                if i % 3 == 0
                else float(rng.uniform(0.9, 2.2))
            )
            if tuned
            else None
        )
        result.append(
            build_case(
                rng,
                f"{case_seed}_{i}",
                families[i % len(families)],
                size,
                size,
                vm=strength,
                density=float(rng.uniform(0.06, 0.14)),
            )
        )
    return result


def sources(case: Case, site: int) -> ComplexArray:
    """Return the two electron-spin point sources for one LDOS query."""
    rhs = np.zeros((case.matrix.shape[0], 2), dtype=np.complex128)
    rhs[4 * site + np.arange(2), np.arange(2)] = 1.0
    return rhs


def _train_query(
    problem: Problem,
    rng: np.random.Generator,
    *,
    tuned: bool,
    epoch_fraction: float,
) -> tuple[complex, ComplexArray]:
    if tuned:
        return _stratified_query(problem, rng, epoch_fraction)
    site = int(rng.choice(problem.case.sites))
    energy = float(rng.uniform(-0.075, 0.075)) if rng.random() > 0.2 else 0.0
    eta = float(10 ** rng.uniform(-2.3, -1.35))
    rhs = sources(problem.case, site)
    # Include an extended impurity probe to exercise source superposition.
    extended = np.zeros(rhs.shape[0], dtype=np.complex128)
    orbitals = (4 * problem.case.sites[:, None] + np.arange(4)).ravel()
    extended[orbitals] = rng.choice((1, -1, 1j, -1j), size=len(orbitals))
    extended /= np.linalg.norm(extended)
    return complex(energy, eta), np.column_stack((rhs, extended))


def _stratified_query(
    problem: Problem, rng: np.random.Generator, epoch_fraction: float
) -> tuple[complex, ComplexArray]:
    case = problem.case
    # Cover both sides of zero and resolve the narrow evaluation broadening.
    anchors = (0.0, -0.012, 0.012, -0.036, 0.036, -0.066, 0.066)
    energy = float(rng.choice(anchors) + rng.uniform(-0.005, 0.005))
    broadening = (
        (0.022, 0.035, 0.012) if epoch_fraction < 0.3 else (0.006, 0.012, 0.022)
    )
    eta = float(rng.choice(broadening) * rng.uniform(0.86, 1.14))
    choice = int(rng.integers(5))
    site = int(case.sites[0 if choice == 0 else len(case.sites) // 2])
    if choice == 2:
        site = int(rng.choice(case.sites))
    if choice >= 3:
        candidates = torch.where(
            (case.features[4].flatten() == 0) & (case.features[5].flatten() > 0.4)
        )[0].numpy()
        if len(candidates):
            site = int(rng.choice(candidates))
    rhs = np.zeros((case.matrix.shape[0], 3), dtype=np.complex128)
    spin = 2 * int(rng.integers(2)) + np.arange(2)
    rhs[4 * site + spin, np.arange(2)] = 1
    orbitals = (4 * case.sites[:, None] + np.arange(4)).ravel()
    rhs[orbitals, 2] = rng.choice((1, -1, 1j, -1j), size=len(orbitals))
    rhs[:, 2] /= np.linalg.norm(rhs[:, 2])
    return complex(energy, eta), rhs


def train(
    model: LearnedOperator,
    training: list[Problem],
    validation: list[Problem],
    *,
    epochs: int,
    seed: int,
    out: Path,
) -> list[dict[str, float]]:
    """Train with matched probes, selecting checkpoints by validation loss."""
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed + 1000)
    validation_queries = []
    for i, problem in enumerate(validation):
        if model.tuned:
            z, rhs = _stratified_query(problem, np.random.default_rng(438 + i), 1.0)
        else:
            z = complex((0.0, 0.04, -0.04)[i % 3], (0.006, 0.025)[i % 2])
            rhs = sources(problem.case, int(problem.case.sites[0]))
        validation_queries.append(make_query(problem, z, rhs))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, 1e-4)
    best = float("inf")
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        losses, gradients = [], []
        model.train()
        for index in rng.permutation(len(training)):
            problem = training[index]
            z, rhs = _train_query(
                problem, rng, tuned=model.tuned, epoch_fraction=epoch / epochs
            )
            loss = residual_loss(model, problem, make_query(problem, z, rhs))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(loss.item())
            gradients.append(gradient.item())
        model.eval()
        with torch.no_grad():
            loss_validation = float(
                np.mean(
                    [
                        residual_loss(model, problem, query).item()
                        for problem, query in zip(
                            validation, validation_queries, strict=True
                        )
                    ]
                )
            )
        history.append(
            {
                "epoch": float(epoch),
                "train": float(np.mean(losses)),
                "validation": loss_validation,
                "gradient_norm": float(np.mean(gradients)),
                "learning_rate": float(schedule.get_last_lr()[0]),
                "seconds": perf_counter() - started,
            }
        )
        if loss_validation < best:
            best = loss_validation
            torch.save(model.state_dict(), out / "model.pt")
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            logger.info(
                "Seed {} {} | epoch {:02d}/{} | train {:.5g} | validation {:.5g}",
                seed,
                model.name,
                epoch,
                epochs,
                history[-1]["train"],
                loss_validation,
            )
        schedule.step()
    write_table(out / "history.csv", history)
    plot_training(history, out)
    model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    return history
