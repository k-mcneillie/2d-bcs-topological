"""Train and compare five BdG operators on the same held-out Green queries."""

from collections import defaultdict
from pathlib import Path

import torch
from loguru import logger

from bcs_pinn.experiments.operator_comparison.benchmark import benchmark, test_cases
from bcs_pinn.experiments.operator_comparison.operators import (
    MODELS,
    LearnedOperator,
    prepare_problem,
)
from bcs_pinn.experiments.operator_comparison.summary import (
    plot_training_comparison,
    summarise,
)
from bcs_pinn.experiments.operator_comparison.training import make_cases, train
from bcs_pinn.experiments.reporting import (
    _positive_int,
    run_parser,
    start_run,
    write_table,
)


def main() -> None:
    """Train every model and benchmark them with a common exact reference."""
    parser = run_parser(__doc__ or "", Path("results/runs/bdg_operator_comparison"))
    parser.add_argument("--rank", type=_positive_int, default=16)
    parser.add_argument("--repeats", type=_positive_int, default=2)
    parser.add_argument("--frequencies", type=_positive_int, default=7)
    parser.add_argument("--case-seed", type=int, default=318)
    parser.add_argument(
        "--tuned", action="store_true", help="Use tailored decoders and sampling."
    )
    parser.add_argument(
        "--train-only", action="store_true", help="Save checkpoints and training plots."
    )
    args = parser.parse_args()
    start_run(args)
    training = [
        prepare_problem(case)
        for case in make_cases(args.case_seed, args.train_cases, tuned=args.tuned)
    ]
    validation = [
        prepare_problem(case)
        for case in make_cases(args.case_seed + 1, args.val_cases, tuned=args.tuned)
    ]
    tests = [] if args.train_only else [prepare_problem(case) for case in test_cases()]
    if args.rank > min(
        4 * len(problem.sites) for problem in training + validation + tests
    ):
        parser.error("--rank exceeds the number of impurity orbitals in a case")
    logger.info(
        "Prepared {} training, {} validation and {} held-out Hamiltonians",
        len(training),
        len(validation),
        len(tests),
    )

    histories: dict[str, list[list[dict[str, float]]]] = defaultdict(list)
    results = []
    model_rows = []
    for seed in range(args.seed, args.seed + args.repeats):
        directory = args.out / f"seed_{seed}"
        models = []
        for name in MODELS:
            torch.manual_seed(seed)
            model = LearnedOperator(name, args.rank, tuned=args.tuned)
            count = sum(p.numel() for p in model.parameters())
            logger.info("Seed {} | {} | {} trainable parameters", seed, name, count)
            history = train(
                model,
                training,
                validation,
                epochs=args.epochs,
                seed=seed,
                out=directory / name,
            )
            histories[name].append(history)
            model_rows.append(
                {
                    "seed": seed,
                    "method": name,
                    "parameters": count,
                    "training_seconds": sum(r["seconds"] for r in history),
                    "best_validation": min(r["validation"] for r in history),
                }
            )
            models.append(model)
        if tests:
            results.extend(
                benchmark(tests, models, args.rank, seed, args.frequencies, directory)
            )
    write_table(args.out / "models.csv", model_rows)
    plot_training_comparison(histories, args.out, relative_first_epoch=args.tuned)
    if results:
        summarise(results, args.out)
    logger.success("Saved comparison to {}", args.out)


if __name__ == "__main__":
    main()
