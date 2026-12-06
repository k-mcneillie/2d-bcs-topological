"""Checks against the sparse hard-open BdG reference."""

import numpy as np
import pytest
import torch


def test_stencil_and_sine_propagator_match_sparse_reference() -> None:
    pytest.importorskip("bernd.hamiltonian")
    from bcs_pinn.experiments.bdg import (
        apply_clean,
        apply_clean_torch,
        apply_hamiltonian,
        clean_inverse,
    )
    from bcs_pinn.experiments.cases import build_case

    rng = np.random.default_rng(9)
    case = build_case(rng, "stencil", "helix", 9, 7, length=4, vm=1.1)
    field = rng.normal(size=(*case.shape, 4, 2)) + 1j * rng.normal(
        size=(*case.shape, 4, 2)
    )
    rhs = field.reshape(-1, 2)
    potential = case.potential.reshape(*case.shape, 4, 4)
    onsite = torch.from_numpy(potential + case.clean_onsite)
    actual = apply_hamiltonian(torch.from_numpy(field), onsite, case.params.t)
    np.testing.assert_allclose(actual.numpy().reshape(-1, 2), case.matrix @ rhs)

    z = 0.017 + 0.012j
    inverse = clean_inverse(case, z)
    sci = apply_clean(field, inverse)
    tensor = apply_clean_torch(torch.from_numpy(field), torch.from_numpy(inverse))
    np.testing.assert_allclose(tensor.numpy(), sci, atol=1e-12)
    h0_sci = (case.matrix @ sci.reshape(-1, 2)).reshape(field.shape) - potential @ sci
    np.testing.assert_allclose(z * sci - h0_sci, field, atol=1e-12)
