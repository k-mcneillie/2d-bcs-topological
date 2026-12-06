"""Regression coverage for orthonormality and label-free subspace learning."""

import numpy as np
import pytest
import torch


def test_subspace_respects_particle_hole_symmetry_and_trains() -> None:
    pytest.importorskip("bernd.hamiltonian")
    from bcs_pinn.experiments.bdg import clean_inverse
    from bcs_pinn.experiments.cases import build_case
    from bcs_pinn.experiments.subspace import RANK, SubspaceNetwork, ritz, trace_loss

    torch.manual_seed(9)
    case = build_case(np.random.default_rng(9), "subspace", "helix", 9, 7, length=4)
    model = SubspaceNetwork()
    inverse = torch.from_numpy(clean_inverse(case, 0.01j))
    for lift in (None, inverse):
        with torch.no_grad():
            basis = model(case.features, lift).numpy()
        particle_hole = basis[..., [2, 3, 0, 1], :].conj()
        np.testing.assert_allclose(basis, particle_hole, atol=1e-12)
        basis = basis.reshape(-1, RANK)
        np.testing.assert_allclose(basis.conj().T @ basis, np.eye(RANK), atol=1e-12)
        energies = ritz(case, basis).energies
        np.testing.assert_allclose(energies, -energies[::-1], atol=1e-12)
    trace_loss(model, case, inverse).backward()
    gradient = model.output[-1].weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0
