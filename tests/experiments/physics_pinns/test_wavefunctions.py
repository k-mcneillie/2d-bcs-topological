"""Check the open chiral stencil and the wavefunction objective."""

import numpy as np
import scipy.sparse as sp
import torch

from bcs_pinn.experiments.chiral_modes.physics import chiral_block
from bcs_pinn.experiments.physics_pinns.wavefunctions import (
    apply,
    build_case,
    objective,
)
from bernd.hamiltonian import build_hamiltonian


def test_staggered_stencil_matches_sparse_hamiltonian() -> None:
    case = build_case("test", (6, 9), 5, 1.6, -3.6, 1.0, defect=0.4)
    sparse = build_hamiltonian(case.lattice, case.params, case.impurities, case.vm)
    y, x = np.indices((6, 9))
    stagger = sp.diags(np.repeat((-1.0) ** (x + y).ravel(), 2))
    block = (stagger @ chiral_block(sparse) @ stagger).toarray()
    field = torch.randn(6, 9, 2, dtype=torch.float64)
    np.testing.assert_allclose(
        apply(case, field).flatten(), block @ field.numpy().ravel()
    )
    np.testing.assert_allclose(
        apply(case, field, transpose=True).flatten(), block.T @ field.numpy().ravel()
    )
    left, singular, right_t = np.linalg.svd(block)
    pair = torch.from_numpy(np.stack((left[:, -1], right_t[-1])).reshape(2, 6, 9, 2))
    folded, variance, energy = objective(case, pair)
    np.testing.assert_allclose(folded.item(), singular[-1] ** 2, atol=1e-14)
    np.testing.assert_allclose(energy.item(), singular[-1], atol=1e-14)
    assert variance.item() < 1e-25
