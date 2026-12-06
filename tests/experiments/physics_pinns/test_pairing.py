"""Check the local pairing convention and the finite-temperature gap equation."""

import numpy as np
import torch

from bcs_pinn.experiments.physics_pinns.pairing import (
    build_case,
    free_energy,
    gap_residual,
    hamiltonian,
)
from bernd.hamiltonian import BdGParams, build_hamiltonian
from bernd.impurities.impurity import Impurity
from bernd.lattice import Lattice


def test_uniform_pairing_agrees_with_existing_hamiltonian() -> None:
    impurities = (Impurity(1, 2, theta=0.37),)
    case = build_case("test", (5, 6), impurities, 0.8, -1.3, 3.0, 0.18)
    delta = torch.full((5, 6), 0.43, dtype=torch.float64)
    expected = build_hamiltonian(
        Lattice(6, 5, "open"), BdGParams(mu=-1.3, delta=0.43), impurities, 0.8
    )
    np.testing.assert_allclose(hamiltonian(case, delta), expected.toarray())


def test_thermal_gap_equation_is_free_energy_gradient() -> None:
    case = build_case("test", (3, 4), (Impurity(1, 1),), 0.8, -1.3, 3.0, 0.18)
    delta = torch.linspace(0.2, 0.5, 12, dtype=torch.float64).reshape(3, 4)
    delta.requires_grad_()
    gradient = torch.autograd.grad(free_energy(case, delta), delta)[0]
    residual, _ = gap_residual(case, delta.detach())
    torch.testing.assert_close(gradient, 2 * residual / case.interaction)
    assert abs(free_energy(case, torch.zeros_like(delta)).item()) < 1e-12
