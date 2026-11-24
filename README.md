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

## Citation

If you use this code, data structures, or methodology in your research, please
cite the reference paper in `docs/` ("Numerical investigation of topological
states near magnetic structures on a superconductor") and this repository.
