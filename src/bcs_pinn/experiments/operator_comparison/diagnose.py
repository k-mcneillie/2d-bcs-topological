"""Compare initial and tailored checkpoints at a short, matched solver budget."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from scipy.sparse.linalg import splu

from bcs_pinn.experiments.operator_comparison.benchmark import (
    initial_guesses,
    test_cases,
)
from bcs_pinn.experiments.operator_comparison.operators import (
    MODELS,
    LearnedOperator,
    make_query,
    prepare_problem,
)
from bcs_pinn.experiments.operator_comparison.refinement import ImpurityRefiner
from bcs_pinn.experiments.operator_comparison.training import sources
from bcs_pinn.experiments.preconditioner import shifted_matrix
from bcs_pinn.experiments.reporting import Scalar, plt, save_figure, write_table


def _load(path: Path, seed: int) -> tuple[int, list[LearnedOperator]]:
    with (path / "run.json").open() as stream:
        meta = json.load(stream)
    rank = int(meta["rank"])
    models = []
    for name in MODELS:
        model = LearnedOperator(name, rank, tuned=bool(meta.get("tuned", False)))
        model.load_state_dict(
            torch.load(path / f"seed_{seed}" / name / "model.pt", weights_only=True)
        )
        model.eval()
        models.append(model)
    return rank, models


def compare(initial: Path, tailored: Path, seed: int, out: Path) -> None:
    """Score raw columns across the sweep and short refinement at zero energy."""
    baseline_rank, initial_models = _load(initial, seed)
    rank, tailored_models = _load(tailored, seed)
    if rank != baseline_rank:
        raise ValueError("The diagnostic needs a matched basis rank")

    rows: list[dict[str, Scalar]] = []
    out.mkdir(parents=True, exist_ok=False)
    logger.add(out / "run.log", colorize=False)
    for case in test_cases():
        problem = prepare_problem(case)
        default = initial_guesses(problem, rank, initial_models)
        tailored_guesses = initial_guesses(problem, rank, tailored_models)[3:]
        groups = (
            ("Classical", default[:3]),
            ("Initial", default[3:]),
            ("Tailored", tailored_guesses),
        )
        site = int(
            case.sites[len(case.sites) // 2]
            if case.family == "disorder"
            else case.sites[0]
        )
        rhs = sources(case, site)
        for eta in (0.006, 0.022):
            for omega in np.linspace(-0.075, 0.075, 7):
                query = make_query(problem, complex(omega, eta), rhs)
                matrix = shifted_matrix(case, query.z)
                exact = splu(matrix).solve(rhs)
                refiner = (
                    ImpurityRefiner(problem, query.inverse.numpy())
                    if abs(omega) < 1e-15
                    else None
                )
                for group, guesses in groups:
                    for guess in guesses:
                        raw = guess.action(query).reshape(rhs.shape).numpy()
                        clean = query.clean.reshape(rhs.shape).numpy()
                        for column in range(rhs.shape[1]):
                            residual: Scalar = ""
                            count: Scalar = ""
                            if refiner is not None:
                                value, count, _ = refiner.solve(
                                    rhs[:, column],
                                    clean[:, column],
                                    raw[:, column],
                                    restart=20,
                                    cycles=1,
                                )
                                residual = float(
                                    np.linalg.norm(matrix @ value - rhs[:, column])
                                )
                            error = np.linalg.norm(raw[:, column] - exact[:, column])
                            rows.append(
                                {
                                    "case": case.name,
                                    "omega": float(omega),
                                    "eta": eta,
                                    "spin": column,
                                    "protocol": group,
                                    "method": guess.name,
                                    "raw_error": float(
                                        error / np.linalg.norm(exact[:, column])
                                    ),
                                    "residual_after_20": residual,
                                    "iterations": count,
                                }
                            )
        logger.info("Completed short-budget checks for {}", case.name)
    write_table(out / "queries.csv", rows)
    _report(rows, out)


def _report(rows: list[dict[str, Scalar]], out: Path) -> None:
    groups: dict[tuple[str, str], list[dict[str, Scalar]]] = defaultdict(list)
    for row in rows:
        key = str(row["protocol"]), str(row["method"])
        groups[key].append(row)
    values: list[dict[str, Scalar]] = []
    for (protocol, method), group in groups.items():
        residuals = [
            float(r["residual_after_20"]) for r in group if r["residual_after_20"] != ""
        ]
        values.append(
            {
                "protocol": protocol,
                "method": method,
                "columns": len(group),
                "short_budget_columns": len(residuals),
                "median_raw_error": float(
                    np.median([float(r["raw_error"]) for r in group])
                ),
                "median_residual_after_20": float(np.median(residuals)),
            }
        )
    write_table(out / "summary.csv", values)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, field, ylabel in zip(
        axes,
        ("median_raw_error", "median_residual_after_20"),
        (
            "Median raw relative Green error",
            "Median residual at zero energy after ≤20 steps",
        ),
        strict=True,
    ):
        for proto, marker in (("Initial", "o"), ("Tailored", "s")):
            scores = {(v["method"], v["protocol"]): float(v[field]) for v in values}
            axis.semilogy(
                MODELS,
                [scores[name, proto] for name in MODELS],
                marker + "-",
                label=proto,
            )
        for method, style in (("Clean", ":"), ("Recycled Krylov", "--")):
            axis.axhline(
                scores[method, "Classical"], linestyle=style, color="0.35", label=method
            )
        axis.set(ylabel=ylabel, xlabel="Model")
        axis.grid(alpha=0.2)
    axes[-1].legend(fontsize=8)
    save_figure(fig, out / "tuning_comparison.png")
    logger.success("Saved paired study to {}", out)


def main() -> None:
    """Load both experiment checkpoints and reproduce the short-budget check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--tailored", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    compare(args.initial, args.tailored, args.seed, args.out)


if __name__ == "__main__":
    main()
