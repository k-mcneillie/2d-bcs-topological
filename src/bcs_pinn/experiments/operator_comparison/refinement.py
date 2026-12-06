"""Classical warm starts and residual-checked impurity-space refinement."""

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import LinearOperator, gmres, splu

from bcs_pinn.experiments.bdg import apply_clean, majorana_transform
from bcs_pinn.experiments.cases import ComplexArray
from bcs_pinn.experiments.operator_comparison.operators import (
    REFERENCE_SHIFT,
    Basis,
    Problem,
    project_hamiltonian,
)
from bcs_pinn.experiments.subspace import trial_basis

TOLERANCE = 1e-8
type Action = Callable[[ComplexArray], ComplexArray]


def random_basis(problem: Problem, rank: int, rng: np.random.Generator) -> Basis:
    """Project onto random impurity sources propagated by the clean substrate."""
    source = torch.from_numpy(rng.normal(size=(*problem.case.shape, 4, rank)))
    basis = trial_basis(source, problem.case.features[4], problem.lift)
    return project_hamiltonian(problem, basis)


def recycled_basis(problem: Problem, rank: int, rng: np.random.Generator) -> Basis:
    """Reuse a block rational Krylov basis built at one seed energy."""
    case = problem.case
    dimension = case.matrix.shape[0]
    factor = splu(
        (REFERENCE_SHIFT * sp.eye(dimension, format="csc") - case.matrix).tocsc()
    )
    transform = majorana_transform().numpy()
    width = min(rank, 4)
    block = np.zeros((case.lattice.n_sites, 4, width))
    block[case.sites] = rng.normal(size=(len(case.sites), 4, width))
    columns = np.empty((dimension, 0))
    while columns.shape[1] < rank:
        source = (transform @ block).reshape(dimension, width)
        lifted = (1j * factor.solve(source)).reshape(-1, 4, width)
        real = (transform.conj().T @ lifted).real.reshape(dimension, width)
        for _ in range(2):
            real -= columns @ (columns.T @ real)
        q, _ = np.linalg.qr(real, mode="reduced")
        columns = np.concatenate((columns, q[:, : rank - columns.shape[1]]), axis=1)
        block = q.reshape(-1, 4, width)
    nambu = transform @ columns.reshape(*case.shape, 4, rank)
    return project_hamiltonian(problem, torch.from_numpy(nambu))


class ImpurityRefiner:
    """Check an approximate Green column by solving its exact scattering equation."""

    def __init__(self, problem: Problem, inverse: ComplexArray) -> None:
        case = problem.case
        self.ny, self.nx = case.shape
        self.shape = case.matrix.shape
        self.orbitals = (4 * case.sites[:, None] + np.arange(4)).ravel()
        self.potential = case.potential[case.sites]
        self.inverse = inverse
        size = len(self.orbitals)
        self.operator = LinearOperator(
            (size, size), matvec=self._matvec, dtype=np.complex128
        )

    def clean(self, value: ComplexArray) -> ComplexArray:
        """Apply the boundary-matched clean resolvent to dense sources."""
        field = value.reshape(self.ny, self.nx, 4, -1)
        return apply_clean(field, self.inverse).reshape(value.shape)

    def _scatter(self, field: ComplexArray) -> ComplexArray:
        selected = field[self.orbitals].reshape(-1, 4, 1)
        return np.asarray(self.potential @ selected, dtype=np.complex128).reshape(-1)

    def _lift(self, local_source: ComplexArray) -> ComplexArray:
        field = np.zeros(self.shape[0], dtype=np.complex128)
        field[self.orbitals] = local_source
        return self.clean(field)

    def _matvec(self, local_source: ComplexArray) -> ComplexArray:
        return local_source - self._scatter(self._lift(local_source))

    def solve(
        self,
        rhs: ComplexArray,
        clean: ComplexArray,
        guess: ComplexArray,
        *,
        restart: int = 30,
        cycles: int = 4,
    ) -> tuple[ComplexArray, int, int]:
        """Refine in impurity space and return the reconstructed lattice column."""
        counter: list[float] = []
        source = self._scatter(clean)
        start = self._scatter(guess)
        value, info = gmres(
            self.operator,
            source,
            x0=start,
            atol=TOLERANCE * np.linalg.norm(rhs),
            rtol=0.0,
            restart=restart,
            maxiter=cycles,
            callback=counter.append,
            callback_type="pr_norm",
        )
        return clean + self._lift(value), len(counter), int(info)
