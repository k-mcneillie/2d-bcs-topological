"""Model comparison tables for accuracy, fallback and amortised timings."""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from loguru import logger

from bcs_pinn.experiments.reporting import Scalar, plt, save_figure, write_table

METHODS = (
    "Sparse LU",
    "Exact T-matrix",
    "Clean",
    "Random lift",
    "Recycled Krylov",
    "grid",
    "gnn",
    "transformer",
    "ngo",
    "fno",
)


def _duration(row: dict[str, Scalar]) -> float:
    return (
        float(row["query_setup_seconds"])
        + float(row["query_solve_seconds"])
        + float(row["fallback_seconds"])
    )


def summarise(rows: list[dict[str, Scalar]], out: Path) -> list[dict[str, Scalar]]:
    """Aggregate a sweep with one encoding cost per method and configuration."""
    sweeps: dict[tuple[int, str, str], list[dict[str, Scalar]]] = defaultdict(list)
    for row in rows:
        key = (int(row["seed"]), str(row["case"]), str(row["method"]))
        sweeps[key].append(row)
    totals: list[dict[str, Scalar]] = [
        {
            "seed": seed,
            "case": case,
            "method": method,
            "encode_seconds": float(points[0]["encode_seconds"]),
            "sweep_seconds": float(points[0]["encode_seconds"])
            + sum(map(_duration, points)),
            "fallback_columns": sum(int(p["fallback_columns"]) for p in points),
            "columns": sum(int(p["columns"]) for p in points),
        }
        for (seed, case, method), points in sweeps.items()
    ]
    scores: list[dict[str, Scalar]] = []
    for method in METHODS:
        values = [row for row in rows if row["method"] == method]
        times = [
            float(row["sweep_seconds"]) for row in totals if row["method"] == method
        ]
        fallback = sum(int(row["fallback_columns"]) for row in values)
        count = sum(int(row["columns"]) for row in values)
        ldos_error = [
            abs(float(r["raw_ldos"]) - float(r["reference_ldos"])) for r in values
        ]
        scores.append(
            {
                "method": method,
                "median_raw_relative_error": float(
                    np.median([float(r["raw_relative_error"]) for r in values])
                ),
                "p95_raw_relative_error": float(
                    np.quantile([float(r["raw_relative_error"]) for r in values], 0.95)
                ),
                "p95_raw_ldos_error": float(np.quantile(ldos_error, 0.95)),
                "mean_sweep_seconds": float(np.mean(times)),
                "median_sweep_seconds": float(np.median(times)),
                "fallback_columns": fallback,
                "columns": count,
                "fallback_fraction": fallback / count,
                "mean_iterations_per_column": sum(int(r["iterations"]) for r in values)
                / count,
                "max_verified_residual": max(
                    float(r["verified_residual"]) for r in values
                ),
            }
        )
        logger.info(
            "{} | median raw error {:.3g} | mean sweep {:.3g}s | fallback {}/{}",
            method,
            scores[-1]["median_raw_relative_error"],
            scores[-1]["mean_sweep_seconds"],
            fallback,
            count,
        )
    write_table(out / "summary.csv", scores)
    write_table(out / "sweeps.csv", totals)
    _plot_metrics(scores, out)
    _summarise_cases(rows, out)
    _plot_ldos(rows, out)
    return scores


def _plot_metrics(scores: Sequence[dict[str, Scalar]], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    positions = np.arange(len(scores))
    labels = [
        str(s["method"]).upper()
        if s["method"] in ("gnn", "ngo", "fno")
        else str(s["method"])
        for s in scores
    ]
    colours = ["0.55"] * 5 + ["tab:blue"] * 5
    panels = (
        ("median_raw_relative_error", "Median raw relative Green error", True),
        ("mean_sweep_seconds", "Mean total time per case sweep (s)", True),
        ("fallback_fraction", "Fraction of columns using LU fallback", False),
    )
    for axis, (key, label, logarithmic) in zip(axes, panels, strict=True):
        values = [float(s[key]) for s in scores]
        if logarithmic:
            axis.set_xscale("log")
            values = [max(v, 1e-15) for v in values]
        axis.barh(positions, values, color=colours)
        axis.set(yticks=positions, yticklabels=labels, xlabel=label)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.2)
    save_figure(fig, out / "solver_comparison.png")


def _plot_ldos(rows: list[dict[str, Scalar]], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    first_seed = min(int(r["seed"]) for r in rows)
    for axis, case in zip(axes, ("ring_40", "disorder_48"), strict=True):
        for method in ("Sparse LU", "grid", "gnn", "transformer", "ngo", "fno"):
            selected = [
                r
                for r in rows
                if r["case"] == case
                and r["seed"] == first_seed
                and r["method"] == method
                and r["eta"] == 0.006
            ]
            axis.plot(
                [float(r["omega"]) for r in selected],
                [float(r["raw_ldos"]) for r in selected],
                "o-" if method == "Sparse LU" else ".--",
                label=method,
            )
        axis.set(
            title=case.replace("_", " "),
            xlabel=r"$omega/t$",
            ylabel="Raw electron LDOS (1/t)",
        )
    axes[-1].legend(fontsize=8)
    save_figure(fig, out / "raw_ldos_comparison.png")


def _summarise_cases(rows: list[dict[str, Scalar]], out: Path) -> None:
    groups: dict[tuple[str, str, float], list[dict[str, Scalar]]] = defaultdict(list)
    for row in rows:
        key = str(row["case"]), str(row["method"]), float(row["eta"])
        groups[key].append(row)
    scores: list[dict[str, Scalar]] = []
    for (case, method, eta), group in groups.items():
        count = sum(int(row["columns"]) for row in group)
        scores.append(
            {
                "case": case,
                "method": method,
                "eta": eta,
                "median_raw_relative_error": float(
                    np.median([float(row["raw_relative_error"]) for row in group])
                ),
                "mean_iterations_per_column": sum(
                    int(row["iterations"]) for row in group
                )
                / count,
                "fallback_fraction": sum(int(row["fallback_columns"]) for row in group)
                / count,
            }
        )
    write_table(out / "summary_by_case.csv", scores)
    cases = list(dict.fromkeys(str(row["case"]) for row in rows))
    methods = METHODS[2:]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for axis, eta in zip(axes, (0.006, 0.022), strict=True):
        values = {
            (row["method"], row["case"]): float(row["fallback_fraction"])
            for row in scores
            if row["eta"] == eta
        }
        grid = np.asarray(
            [[values[method, case] for case in cases] for method in methods]
        )
        heatmap = axis.imshow(grid, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        axis.set(
            title=f"Broadening η = {eta}t",
            yticks=np.arange(len(methods)),
            yticklabels=methods,
        )
        axis.set_xticks(
            np.arange(len(cases)),
            [case.replace("_", " ") for case in cases],
            rotation=26,
        )
    fig.colorbar(heatmap, ax=list(axes), label="Fraction of columns using LU fallback")
    save_figure(fig, out / "fallback_by_case.png")


def plot_training_comparison(
    histories: dict[str, list[list[dict[str, float]]]],
    out: Path,
    *,
    relative_first_epoch: bool = False,
) -> None:
    """Show common objective curves averaged across seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method, groups in histories.items():
        epochs = [r["epoch"] for r in groups[0]]
        for axis, field in zip(axes, ("train", "validation"), strict=True):
            values = np.asarray([[r[field] for r in group] for group in groups])
            if relative_first_epoch:
                values /= values[:, :1]
            axis.semilogy(epochs, values.mean(axis=0), label=method)
            axis.fill_between(
                epochs, values.min(axis=0), values.max(axis=0), alpha=0.12
            )
            label = f"{field.title()} physics loss"
            if relative_first_epoch:
                label += " / epoch 1 loss"
            axis.set(xlabel="Epoch", ylabel=label)
            axis.grid(alpha=0.2)
    axes[-1].legend()
    save_figure(fig, out / "training_comparison.png")
