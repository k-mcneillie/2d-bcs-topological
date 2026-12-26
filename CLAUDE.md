# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

## What this is

Research code for PINN surrogates of a real-space, non-self-consistent 2D BCS superconductor with magnetic impurities. There are two packages:

- `src/bcs_pinn/` (tracked): the surrogate package. So far it holds only `__version__`; no 2D model has been trained.
- `src/bernd/` (gitignored, local only): the exact BdG solver, which provides ground truth and training data. `legacy/` holds the original third-party code (B. Braunecker's, plus the project's MPI drivers). It is kept unchanged for reference and the rest of the package does not import it. The remainder is a refactor held to the same standard as tracked code. Git cannot restore anything here, so back it up before editing, and never commit it.

`docs/pinns.md` is the model roadmap: prior Kitaev-chain work, solver costs, physics results that constrain training labels, and staged pass criteria. Read it before any ML design. The PDF in `docs/` is the reference paper.

## Commands

Use the conda env `pinn-ml-py3.12` (`conda activate pinn-ml-py3.12`). `environment.yml` and the README name an env `2d-bcs-topological`, which does not exist on this machine.

```bash
just check-all                  # ruff --fix (edits files), format check, mypy on bcs_pinn, pytest
pytest tests/test_package.py    # one file
pytest tests/test_package.py::test_package_importable --no-cov   # one test
```

Coverage is on by default and measures only `bcs_pinn`.

### Checking `bernd`

The `just` recipes and the Ruff config leave out `src/bernd`, so check it explicitly. `legacy/` is excluded from these checks.

```bash
ruff check src/bernd tests/bernd --config 'extend-exclude=["src/bernd/legacy"]'
ruff format --check src/bernd tests/bernd --config 'extend-exclude=["src/bernd/legacy"]'
mypy src/bernd --exclude 'src/bernd/legacy' --disable-error-code import-untyped   # scipy/h5py stubs are not installed
```

**`tests/bernd` currently fails at collection** (`No module named 'bernd.…'`), so plain `pytest` and `just test` fail too. Its `__init__.py` files make the test directory a package called `bernd`, which shadows `src/bernd`. `--import-mode=importlib` alone does not help. To run these tests without changing the tree, run a copy that has no `__init__.py` files:

```bash
d=$(mktemp -d) && cp -R tests/bernd "$d/cases" && find "$d" -name __init__.py -delete
PYTHONPATH="$PWD/src" MPLBACKEND=Agg pytest --no-cov --import-mode=importlib -c pyproject.toml --rootdir "$d" "$d/cases"
# one test: append -k <name>
```

### Running the solver

`bernd` is run from the repo root with `PYTHONPATH=src`. Output goes under `results/` unless `--out` is given. Sweep and dataset runs refuse to replace an existing file without `--overwrite`.

```bash
PYTHONPATH=src python -m bernd.sweep src/bernd/configs/smoke_40x40.toml        # one Vm sweep, HDF5 + figures
PYTHONPATH=src python -m bernd.dataset src/bernd/configs/dataset_smoke_40x40.toml   # ML dataset
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m bernd.topology phase-diagram   # also: bands, strips, length-scaling, ring-flux CONFIG
PYTHONPATH=src python -m bernd.plotting.compare RUN.h5 [RUN.h5 ...] --out FIG.png
```

One BLAS thread makes the small ribbon scans about 3x faster. Dense full solves (`[inspect] full_solve`) are infeasible much beyond 60x60.

After refactoring the solver, also rerun the smoke sweep and dataset into a separate `--out` and compare the HDF5 arrays with the earlier output. Differences of about 1e-14 are ARPACK noise.

## Solver architecture

Data flow: TOML config → `ImpuritySpec.build` (`impurities/`: ordered site positions, then a spin texture along that order) → `hamiltonian.py` → `spectrum/` → `topology/` labels and markers → HDF5 → `plotting/`.

- The Hamiltonian is split as `H(Vm) = H0 + Vm * H_mag`. Both pipelines build the sparse terms once and rescale them for each point. `build_hamiltonian` is for single points.
- `sweep/` studies one structure over Vm. `dataset/` covers structures x mu x Vm and reuses the config parsers from `sweep/config.py`. Unknown TOML keys raise an error.
- The two HDF5 schemas are versioned separately and documented in the docstrings of `sweep/storage/__init__.py` and `dataset/storage.py`. A layout change needs a version bump, an updated docstring and matching writer and reader code.
- `spectrum/low_energy.py` (sparse shift-invert) serves sweeps and datasets. `spectrum/full_spectrum.py` (dense) computes on-site observables. Eigenvector phases, and rotations within degenerate levels, are arbitrary, so stored densities are averaged over degenerate groups. New targets must also be gauge invariant. The ARPACK workarounds in `low_energy.py` (real-matrix path, QR within each group) are deliberate.

### Conventions that are easy to get wrong

- Site index is `x + y * nx`, and lattice maps are shaped `(ny, nx)`.
- The real-space basis is ordered per site as `[p_up, p_dn, h_up, h_dn]`. The ribbon and Pfaffian code instead uses block form (all particle components, then all hole components).
- Hopping is **+t**, while the Carroll & Braunecker papers use −t. Their `k_x = 0` is `k_x = pi` here.
- The `chain_majorana_number` and `chain_gap` labels describe the **infinite straight reference chain** with the same texture, not the finite structure. Short chains and rings can disagree with them.
- A Pfaffian sign counts as a phase only if the spectrum is gapped. Ferromagnetic chains become gapless above `Vm = sqrt(4 t Δ)`, even where the sign flips.
