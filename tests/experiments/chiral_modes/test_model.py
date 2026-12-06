"""Check learned trial sources and their folded variational objective."""

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("name", ["gnn", "fno", "transformer", "endpoint"])
def test_learned_chiral_ritz_objective_is_trainable(name: str) -> None:
    pytest.importorskip("bernd.hamiltonian")
    from bcs_pinn.experiments.chiral_modes.model import ChiralSources
    from bcs_pinn.experiments.chiral_modes.physics import build_chain, folded_ritz

    torch.manual_seed(19)
    case = build_chain("tiny", "test", 9, 7, 5, 1.5, -3.6, 1.0)
    model = ChiralSources(name, 4)
    energies, coefficients = folded_ritz(case, model(case))
    left, right = tuple(
        lift @ column.detach().numpy()
        for lift, column in zip(case.lifts, coefficients, strict=True)
    )
    actual = [
        np.linalg.norm(case.block.T @ left) ** 2,
        np.linalg.norm(case.block @ right) ** 2,
    ]
    np.testing.assert_allclose(energies.detach().numpy(), actual, atol=1e-11)
    np.testing.assert_allclose([np.linalg.norm(left), np.linalg.norm(right)], 1.0)
    energies.mean().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(gradient.abs().max() > 0 for gradient in gradients)
