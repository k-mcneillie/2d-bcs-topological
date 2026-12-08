# 2D BCS Topological — PINN Surrogates

Physics-informed neural network (PINN) surrogates for the real-space 2D BCS
superconductor Hamiltonian with magnetic impurities.

The ground-truth model — a fully real-space, non-self-consistent 2D BCS
superconductor with on-site s-wave pairing and magnetic/scalar impurities —
lives in `src/bernd/` (third-party code, kept local and untracked). This
repository builds PINN surrogates of that Hamiltonian so that many impurity
configurations can be evaluated quickly, enabling semi-supervised or
unsupervised training and systematic scans of magnetic impurity patterns to
study the localisation of topological states.

## Repository layout

- `src/bcs_pinn/` — the PINN package (tracked)
- `src/bernd/` — third-party ground-truth Hamiltonian code (local only, gitignored)
- `docs/` — reference paper describing the physics
- `data/` — local datasets (`raw/` immutable, `processed/` transformed; gitignored)
- `results/` — run outputs (`figures/`, `logs/`, `tables/`; gitignored)
- `notebooks/` — exploration notebooks
- `references/` — additional references
- `tests/` — pytest suite

## Setup

```bash
conda env create -f environment.yml
conda activate 2d-bcs-topological
```

Alternatively, with an existing environment:

```bash
pip install -e .[dev]
```

## Quality gates

```bash
just           # list available commands
just test      # run the pytest suite with coverage
just check-all # lint + format check + types + tests
```

## Label-free BdG experiments

The experiments use the local `src/bernd` solver and one uniform,
hard-open square-lattice Hamiltonian with fixed singlet pairing. From the
repository root, use a fresh output directory for each run.

```bash
export PYTHONPATH=src MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
python -m bcs_pinn.experiments.subspace --out results/runs/subspace
python -m bcs_pinn.experiments.subspace --raw-basis --out results/runs/subspace_raw
python -m bcs_pinn.experiments.preconditioner --out results/runs/preconditioner
python -m bcs_pinn.experiments.operator_comparison --out results/runs/operator_comparison
python -m bcs_pinn.experiments.chiral_modes --out results/runs/chiral_modes
```

The entry points accept `--seed`, `--epochs`, `--train-cases`,
`--val-cases`, and `--threads`. The defaults use seed 17, 32 epochs, 48
training configurations and 12 validation configurations on CPU. Each run
saves a Loguru log, run metadata, the best validation checkpoint, training
history, benchmark CSV tables, numerical outputs and PNG plots.

- **Subspace.** The network learns four real Majorana trial columns with
  the trace objective `||HU||²_F / (4 t²)`. By default the clean resolvent
  propagates trial sources from impurity sites before orthonormalisation.
  The raw-basis run ablates this step. Evaluation compares reference
  projectors, Ritz residuals, pole energies and low-energy LDOS. The
  refinement plot compares learned, random and clean-lifted random starts
  at the same number of inverse-filter steps where applicable.
- **Preconditioner.** The network learns a complex-linear correction to
  the clean resolvent using the shifted-system residual. Benchmarks compare
  bare, clean and learned GMRES with sparse LU and exact impurity
  scattering. The timing tables include setup and any LU fallback for the
  learned solver. The Green-function maps and LDOS error plots include the
  raw iterative output so the effect of fallback is visible.
- **Operator comparison.** The grid encoder, impurity GNN and graph
  transformer share a clean lift and a Galerkin decoder at matched rank.
  The direct Neural Green’s Operator predicts a reduced scattering action.
  The source-linear FNO predicts a correction on the padded lattice.
  All five train against the same shifted-system residual and are compared
  on shared hard-open chain, ring, separated-chain and disorder queries.
  Raw outputs are scored against sparse LU before common impurity-space
  GMRES refinement. Timing includes one encoding per configuration,
  frequency setup, verification and any LU fallback. The comparison
  includes clean, random-lifted and recycled Krylov starts, sparse LU
  and the exact T-matrix. Use `--rank`, `--repeats` and `--frequencies`
  to control the matched basis size, number of seeds and sweep resolution.
  The `--tuned` variant uses a wider geometry and source sampler, a
  minimum-residual decoder for the projected models, and explicit
  impurity-source reconstruction for the NGO and FNO. It uses a
  solver-aligned loss for each decoder. To compare tailored and original
  checkpoints on the same queries at zero energy, run
  `python -m bcs_pinn.experiments.operator_comparison.diagnose --initial ORIGINAL_RUN --tailored TUNED_RUN --out DIAGNOSTIC`.
- **Coplanar chiral modes.** An impurity GNN, chain-offset FNO, transformer,
  and endpoint-conditioned model predict real trial sources in the two
  chiral sectors. Exact clean chiral lifts reconstruct the 2D fields.
  Training uses folded Rayleigh quotients of the exact chiral block.
  Held-out lengths, pitches, lattice sizes and a weak-scattering control
  are scored against singular triplets from an independent numerical SVD.
  The benchmark includes random sources, fixed endpoints, direct per-case
  variational optimisation and a full solve in the lifted space. Use
  `--rank` and `--repeats` to control trial rank and training seeds.

## Exact magnetic-impurity inverse design

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m bcs_pinn.experiments.inverse_design \
  --seed 17 --out results/runs/inverse_design
```

The benchmark recovers the exchange strength and pitch of a known 150-site
helix from partial electron LDOS, creates separated end modes on a weakly
magnetic 40-site chain, and transfers the straight-chain spectra to two
different open lattice arcs. Differential evolution and multistart L-BFGS-B
fit a shared exchange strength and pitch for each lattice geometry. The
150-site recovery assumes known positions and uses noiseless synthetic spectra.

Independent sparse BdG solves check the held-out probe and bias in the recovery.
The end-mode checks require a lowest positive energy at most `0.002 t`, a next
positive energy at least `0.065 t`, and at least 68% of each chiral component's
weight within eight lattice spacings of a distinct endpoint. They also check
off-impurity weight and repeat the mode checks after a `0.15 rad` spin rotation
and, separately, a one-site displacement. The CLI saves spectra, exchange
vectors, timings and acceptance checks as CSV files and exits nonzero if a
benchmark fails.

For programmatic use, `Scattering.ldos` accepts one exchange vector per
impurity and can return analytic directional derivatives. `projected_green`
and `edit_green` support repeated local edits on a set of reserved sites,
including additions and removals. `spectral_density` gives the orbital-resolved
local spectrum, `subgap_energies` locates poles inside the clean pairing gap,
and `ground_state_shift` integrates the fixed-pairing energy difference on the
imaginary axis.

## Citation

If you use this code, data structures, or methodology in your research, please
cite the reference paper in `docs/` ("Numerical investigation of topological
states near magnetic structures on a superconductor") and this repository.
