"""Run one of the three label-free lattice BdG PINN experiments."""

from pathlib import Path

from bcs_pinn.experiments.physics_pinns import inverse, pairing, wavefunctions
from bcs_pinn.experiments.reporting import run_parser, start_run


def main() -> None:
    """Dispatch to a reproducible, independently scored experiment."""
    experiments = {
        "wavefunctions": wavefunctions.run,
        "pairing": pairing.run,
        "inverse": inverse.run,
    }
    parser = run_parser(__doc__ or "", Path("results/runs/bdg_physics_pinn"))
    parser.add_argument("experiment", choices=experiments)
    parser.add_argument(
        "--polish", type=int, default=3, help="Wavefunction L-BFGS steps."
    )
    parser.add_argument(
        "--oscillatory-features",
        action="store_true",
        help="Give the wavefunction model clean-band oscillatory coordinates.",
    )
    parser.add_argument(
        "--broaden-pairing",
        action="store_true",
        help="Sample warmer temperatures and additional lattice sizes for pairing.",
    )
    args = parser.parse_args()
    if args.polish < 0:
        parser.error("--polish must be nonnegative")
    if args.out == parser.get_default("out"):
        args.out /= args.experiment
    experiments[args.experiment](args, start_run(args))


if __name__ == "__main__":
    main()
