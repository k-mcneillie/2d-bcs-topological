"""Run the exact magnetic-impurity inverse-design benchmarks."""

import argparse
from pathlib import Path

from bcs_pinn.experiments.inverse_design.benchmark import benchmark
from bcs_pinn.experiments.reporting import start_run


def main() -> None:
    """Run recovery, creation and transfer checks with a reproducible seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("results/runs/inverse_design"))
    parser.set_defaults(threads=1)
    args = parser.parse_args()
    if args.generations < 1:
        parser.error("--generations must be positive")
    rng = start_run(args)
    if not benchmark(rng, args.generations, args.out):
        raise SystemExit("One or more inverse-design benchmarks failed acceptance.")


if __name__ == "__main__":
    main()
